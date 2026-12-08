"""Split tasks and calibrate offline group sampling."""

import ast
import hashlib
import json
import math
import random


def _canonical(node):
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return str(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant) and type(node.operand.value) is int:
        return str(-node.operand.value)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
        op = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*"}[type(node.op)]
        left, right = _canonical(node.left), _canonical(node.right)
        if op in "+*":
            left, right = sorted((left, right))
        return f"({left}{op}{right})"
    raise ValueError("Biểu thức chỉ nhận số nguyên, ngoặc và +, -, *.")


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu: không phải str -> TypeError.
    # 2. Parse expr thành cây (tự viết parser, hoặc dùng ast.parse(mode="eval") rồi
    #    chỉ cho phép: số nguyên, dấu trừ một ngôi trước số, +, -, *). Sai -> ValueError.
    # 3. canonical(node):
    #        lá số   -> str(int(giá trị))
    #        nút op  -> left, right = canonical(con trái), canonical(con phải)
    #                   nếu op là + hoặc *: sắp (left, right) theo thứ tự từ điển
    #                   trả "(" + left + op + right + ")"
    # 4. return canonical(gốc)
    if not isinstance(expr, str):
        raise TypeError("expr cần là str.")
    try:
        return _canonical(ast.parse(expr, mode="eval").body)
    except (SyntaxError, ValueError) as error:
        raise ValueError("Biểu thức không hợp lệ.") from error


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    # Pseudo-code
    # 1. Kiểm tra từng dòng (id, family, expr, prompt, split) -> ValueError nếu sai.
    # 2. Duyệt rows theo id tăng dần (quy tắc tie-break khi trùng id: xem docstring).
    # 3. Giữ ba tập đã thấy: id, prompt_hash(prompt) (import từ rlvr.prompting),
    #    expr_fingerprint(expr). Trùng bất kỳ tập nào -> bỏ dòng.
    # 4. split = "heldout" nếu family thuộc heldout_families, ngược lại dùng split
    #    gốc (phải là train_pool hoặc dev).
    # 5. return {"train_pool": [...], "dev": [...], "heldout": [...]}
    if not isinstance(rows, list) or not isinstance(heldout_families, tuple):
        raise ValueError("Dữ liệu split sai kiểu.")
    from .prompting import prompt_hash
    result = {key: [] for key in ("train_pool", "dev", "heldout")}
    seen = [set(), set(), set()]
    priority = {"heldout": 0, "dev": 1, "train_pool": 2}
    for row in sorted(rows, key=lambda item: (item.get("id", ""), priority.get(item.get("split"), 3),
                                               json.dumps(item, ensure_ascii=False, sort_keys=True))):
        if (not isinstance(row, dict) or any(not isinstance(row.get(key), str) or not row[key]
                for key in ("id", "family", "expr")) or not isinstance(row.get("prompt"), list)
                or row.get("split") not in ("train_pool", "dev", "heldout")):
            raise ValueError("Dòng dữ liệu không hợp lệ.")
        try:
            fingerprint = expr_fingerprint(row["expr"])
            prompt = prompt_hash(row["prompt"])
        except (TypeError, ValueError):
            raise ValueError("Prompt hoặc biểu thức không hợp lệ.") from None
        if any(value in bucket for bucket, value in zip(seen, (row["id"], prompt, fingerprint))):
            continue
        split = "heldout" if row["family"] in heldout_families else row["split"]
        if split == "heldout":
            result[split].append(row)
        else:
            result[split].append(row)
        for bucket, value in zip(seen, (row["id"], prompt, fingerprint)):
            bucket.add(value)
    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    # Pseudo-code
    # 1. Kiểm tra miền của p và G -> ValueError.
    # 2. return P(cả G mẫu đúng) + P(cả G mẫu sai)
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1 or type(G) is not int or G < 1:
        raise ValueError("p cần thuộc [0,1] và G là số nguyên dương.")
    return float(p ** G + (1 - p) ** G)


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    # Pseudo-code
    # 1. Kiểm tra miền tham số và từng dòng -> ValueError.
    # 2. eligible = các dòng có lo <= c <= hi, sắp theo (abs(c - 4), id).
    #    Ít hơn n dòng -> ValueError.
    # 3. Nếu per_family=False: lấy n id đầu của eligible.
    # 4. Ngược lại: gom eligible theo family; mỗi vòng duyệt family theo tên,
    #    lấy id kế tiếp của family đó (bỏ family đã hết), đến khi đủ n.
    if (type(n) is not int or n < 0 or type(lo) is not int or type(hi) is not int or not 0 <= lo <= hi <= 8
            or type(per_family) is not bool):
        raise ValueError("Tham số calibration không hợp lệ.")
    seen, groups = set(), {}
    for row in passrates:
        if (not isinstance(row.get("id"), str) or not row["id"] or row["id"] in seen
                or not isinstance(row.get("family"), str) or not row["family"]
                or type(row.get("c")) is not int or not 0 <= row["c"] <= 8
                or ("n" in row and row["n"] != 8)):
            raise ValueError("Dòng calibration không hợp lệ.")
        seen.add(row["id"])
        if lo <= row["c"] <= hi:
            groups.setdefault(row["family"], []).append(row)
    for values in groups.values():
        values.sort(key=lambda row: (abs(row["c"] - 4), row["id"]))
    eligible = sum(map(len, groups.values()))
    if eligible < n:
        raise ValueError("Không đủ ID đủ điều kiện.")
    if not per_family:
        return [row["id"] for row in sorted((r for values in groups.values() for r in values),
                                             key=lambda r: (abs(r["c"] - 4), r["id"]))[:n]]
    selected = []
    offset = 0
    while len(selected) < n:
        for family in sorted(groups):
            if offset < len(groups[family]) and len(selected) < n:
                selected.append(groups[family][offset]["id"])
        offset += 1
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    # Pseudo-code
    # 1. Tạo dict id -> c, kiểm id thiếu hoặc lặp -> ValueError.
    # 2. Với mỗi id trong ids: p = c / 8, tính zero_std_prob(p, G).
    # 3. return trung bình (ids rỗng -> 0.0)
    by_id = {row["id"]: row for row in passrates}
    if len(by_id) != len(passrates) or len(set(ids)) != len(ids) or any(key not in by_id for key in ids):
        raise ValueError("ID calibration thiếu hoặc trùng.")
    return sum(zero_std_prob(by_id[key]["c"] / 8, G) for key in ids) / len(ids) if ids else 0.0
