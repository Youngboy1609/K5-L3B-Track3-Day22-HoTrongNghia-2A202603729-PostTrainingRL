"""Pass-at-k and paired, family-stratified intervals."""

import math
import random
from collections import defaultdict


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    if any(type(value) is not int for value in (n, c, k)) or n < 1 or not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("n, c, k không hợp lệ.")
    if n - c < k:
        return 1.0
    numerator = math.comb(n - c, k)
    return 1.0 - numerator / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    if (not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict)
            or not a or set(a) != set(b) or set(a) != set(families) or type(iters) is not int or iters < 1
            or type(seed) is not int or any(not isinstance(key, str) or not key for key in a)
            or any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) for value in (*a.values(), *b.values()))
            or any(not isinstance(value, str) or not value for value in families.values())):
        raise ValueError("Dữ liệu bootstrap không hợp lệ.")
    delta = {key: a[key] - b[key] for key in a}
    grouped = defaultdict(list)
    for key in sorted(delta):
        grouped[families[key]].append(key)
    rng = random.Random(seed)
    samples = []
    for _ in range(iters):
        selected = [rng.choice(keys) for family in sorted(grouped) for keys in [grouped[family]] for _ in range(len(keys))]
        samples.append(sum(delta[key] for key in selected) / len(selected))
    samples.sort()
    return (sum(delta.values()) / len(delta), samples[math.ceil(.025 * iters) - 1],
            samples[math.ceil(.975 * iters) - 1])


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if not rows:
        return {}
    if not isinstance(k_list, (tuple, list)) or not k_list or any(type(k) is not int or k < 1 for k in k_list) or len(set(k_list)) != len(k_list):
        raise ValueError("k_list sai.")
    grouped = defaultdict(list)
    for row in rows:
        required = ("checkpoint", "family", "id", "sample_idx", "greedy", "formatted", "truncated", "correct", "length")
        if (not isinstance(row, dict) or any(key not in row for key in required)
                or any(not isinstance(row[key], str) or not row[key] for key in ("checkpoint", "family", "id"))
                or type(row["sample_idx"]) is not int or row["sample_idx"] < 0
                or any(type(row[key]) is not bool for key in ("greedy", "formatted", "truncated"))
                or type(row["correct"]) is not int or row["correct"] not in (0, 1)
                or type(row["length"]) is not int or row["length"] < 0):
            raise ValueError("Metric row sai schema.")
        grouped[row["checkpoint"]].append(row)
    result = {}
    for checkpoint, values in sorted(grouped.items()):
        def summarize_set(subset):
            ids = defaultdict(list)
            for row in subset:
                if not row["greedy"]:
                    ids[row["id"]].append(row)
            if any(len(items) < max(k_list) for items in ids.values()):
                raise ValueError("Thiếu sample để tính pass@k.")
            out = {f"pass_at_{k}": sum(pass_at_k(len(items), sum(r["correct"] for r in items), k) for items in ids.values()) / len(ids) for k in k_list}
            greedy = [row for row in subset if row["greedy"]]
            out.update(greedy_accuracy=sum(row["correct"] for row in greedy) / len(greedy) if greedy else 0.0,
                       format_rate=sum(row["formatted"] for row in subset) / len(subset),
                       truncation_rate=sum(row["truncated"] for row in subset) / len(subset),
                       mean_length=sum(row["length"] for row in subset) / len(subset))
            return out
        summary = summarize_set(values)
        summary["by_family"] = {family: summarize_set([row for row in values if row["family"] == family]) for family in sorted({row["family"] for row in values})}
        result[checkpoint] = summary
    return result
