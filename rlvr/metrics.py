"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
import math
import random


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_finite_number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if type(n) is not int or type(c) is not int or type(k) is not int:
        raise ValueError("n, c, k phải là int.")
    if not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("Phải thỏa 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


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
    if not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict):
        raise ValueError("a, b và families phải là dict.")
    if type(iters) is not int or iters <= 0:
        raise ValueError("iters phải là int dương.")
    if type(seed) is not int:
        raise ValueError("seed phải là int.")
    keys = set(a.keys())
    if not keys or keys != set(b.keys()) or keys != set(families.keys()):
        raise ValueError("Ba dict phải có cùng tập ID khác rỗng.")
    if any(not _is_nonempty_str(task_id) for task_id in keys):
        raise ValueError("Mọi ID phải là str khác rỗng.")
    if any(not _is_finite_number(a[k]) or not _is_finite_number(b[k]) for k in keys):
        raise ValueError("Giá trị trong a và b phải là số hữu hạn.")
    if any(not _is_nonempty_str(families[k]) for k in keys):
        raise ValueError("Tên họ phải là str khác rỗng.")

    by_family: dict[str, list[float]] = defaultdict(list)
    for task_id in sorted(keys):
        by_family[families[task_id]].append(float(a[task_id]) - float(b[task_id]))
    groups = [by_family[family] for family in sorted(by_family)]

    total_n = len(keys)
    point_estimate = sum(delta for group in groups for delta in group) / total_n

    rng = random.Random(seed)
    boot_means = []
    for _ in range(iters):
        total = 0.0
        for group in groups:
            m = len(group)
            for _ in range(m):
                total += group[rng.randrange(m)]
        boot_means.append(total / total_n)

    boot_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return point_estimate, boot_means[lo_idx], boot_means[hi_idx]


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
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if not isinstance(k_list, (list, tuple)) or any(type(k) is not int or k <= 0 for k in k_list):
        raise ValueError("k_list phải là dãy int dương.")
    if len(set(k_list)) != len(k_list):
        raise ValueError("k_list không được chứa giá trị trùng.")
    k_values = tuple(k_list)
    if not rows:
        return {}

    pairs: dict[tuple[str, str], dict] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        checkpoint = row.get("checkpoint")
        family = row.get("family")
        task_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")
        if not (_is_nonempty_str(checkpoint) and _is_nonempty_str(family) and _is_nonempty_str(task_id)):
            raise ValueError("checkpoint, family và id phải là str khác rỗng.")
        if type(sample_idx) is not int or sample_idx < 0:
            raise ValueError("sample_idx phải là int không âm.")
        if type(greedy) is not bool or type(formatted) is not bool or type(truncated) is not bool:
            raise ValueError("greedy, formatted, truncated phải là bool.")
        if type(correct) is not int or correct not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1.")
        if type(length) is not int or length < 0:
            raise ValueError("length phải là int không âm.")

        key = (checkpoint, task_id)
        entry = pairs.get(key)
        if entry is None:
            entry = {"family": family, "seen_idx": set(), "sampled": [], "greedy": []}
            pairs[key] = entry
        else:
            if entry["family"] != family:
                raise ValueError(f"Cặp ({checkpoint}, {task_id}) có nhiều hơn một họ.")
        if sample_idx in entry["seen_idx"]:
            raise ValueError(f"Trùng sample_idx={sample_idx} ở cặp ({checkpoint}, {task_id}).")
        entry["seen_idx"].add(sample_idx)
        if greedy:
            entry["greedy"].append(row)
        else:
            entry["sampled"].append(row)

    for (checkpoint, task_id), entry in pairs.items():
        if not entry["sampled"] or len(entry["greedy"]) != 1:
            raise ValueError(f"Cặp ({checkpoint}, {task_id}) phải có >=1 mẫu thường và đúng 1 greedy.")
        n_sampled = len(entry["sampled"])
        if any(k > n_sampled for k in k_values):
            raise ValueError(f"k vượt quá số mẫu thường của cặp ({checkpoint}, {task_id}).")

    def compute_bucket(bucket_entries: list[dict]) -> dict:
        all_rows = []
        greedy_rows = []
        pass_sums = {k: 0.0 for k in k_values}
        for entry in bucket_entries:
            sampled = entry["sampled"]
            n_sampled = len(sampled)
            c_sampled = sum(r["correct"] for r in sampled)
            for k in k_values:
                pass_sums[k] += pass_at_k(n_sampled, c_sampled, k)
            greedy_rows.extend(entry["greedy"])
            all_rows.extend(sampled)
            all_rows.extend(entry["greedy"])
        num_ids = len(bucket_entries)
        num_rows = len(all_rows)
        metrics = {f"pass_at_{k}": pass_sums[k] / num_ids for k in k_values}
        metrics["greedy_accuracy"] = sum(r["correct"] for r in greedy_rows) / len(greedy_rows)
        metrics["format_rate"] = sum(1 for r in all_rows if r["formatted"]) / num_rows
        metrics["truncation_rate"] = sum(1 for r in all_rows if r["truncated"]) / num_rows
        metrics["mean_length"] = sum(r["length"] for r in all_rows) / num_rows
        return metrics

    by_checkpoint: dict[str, list[dict]] = defaultdict(list)
    for (checkpoint, _), entry in pairs.items():
        by_checkpoint[checkpoint].append(entry)

    result = {}
    for checkpoint in sorted(by_checkpoint):
        entries = by_checkpoint[checkpoint]
        summary = compute_bucket(entries)
        fam_buckets: dict[str, list[dict]] = defaultdict(list)
        for entry in entries:
            fam_buckets[entry["family"]].append(entry)
        summary["by_family"] = {
            family: compute_bucket(fam_buckets[family])
            for family in sorted(fam_buckets)
        }
        result[checkpoint] = summary
    return result
