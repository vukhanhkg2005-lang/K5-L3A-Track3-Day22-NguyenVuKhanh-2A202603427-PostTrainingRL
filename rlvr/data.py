"""Split tasks and calibrate offline group sampling."""

import json
import math

from rlvr.prompting import prompt_hash

_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}
_VALID_SPLITS = set(_SPLIT_PRIORITY)


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _canonical_node(node) -> str:
    if isinstance(node, int):
        return str(node)
    op, left, right = node
    l_str = _canonical_node(left)
    r_str = _canonical_node(right)
    if op in ("+", "*") and l_str > r_str:
        l_str, r_str = r_str, l_str
    return f"({l_str}{op}{r_str})"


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
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")

    length = len(expr)
    pos = 0

    def skip_ws() -> None:
        nonlocal pos
        while pos < length and expr[pos].isspace():
            pos += 1

    def parse_factor():
        nonlocal pos
        skip_ws()
        if pos >= length:
            raise ValueError("Biểu thức kết thúc bất ngờ.")
        ch = expr[pos]
        if ch == "(":
            pos += 1
            node = parse_expr()
            skip_ws()
            if pos >= length or expr[pos] != ")":
                raise ValueError("Thiếu ngoặc đóng.")
            pos += 1
            return node
        sign = 1
        if ch == "-":
            if pos + 1 >= length or not ("0" <= expr[pos + 1] <= "9"):
                raise ValueError("Dấu âm phải đứng liền trước chữ số ASCII.")
            sign = -1
            pos += 1
        start = pos
        while pos < length and "0" <= expr[pos] <= "9":
            pos += 1
        if pos == start:
            raise ValueError(f"Ký tự không hợp lệ trong biểu thức tại vị trí {pos}.")
        return sign * int(expr[start:pos])

    def parse_term():
        nonlocal pos
        node = parse_factor()
        while True:
            skip_ws()
            if pos < length and expr[pos] == "*":
                pos += 1
                right = parse_factor()
                node = ("*", node, right)
            else:
                return node

    def parse_expr():
        nonlocal pos
        node = parse_term()
        while True:
            skip_ws()
            if pos < length and expr[pos] in ("+", "-"):
                op = expr[pos]
                pos += 1
                right = parse_term()
                node = (op, node, right)
            else:
                return node

    tree = parse_expr()
    skip_ws()
    if pos != length:
        raise ValueError(f"Dư ký tự không hợp lệ tại vị trí {pos}.")
    return _canonical_node(tree)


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
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if not isinstance(heldout_families, (tuple, list, set, frozenset)) or not all(
        _is_nonempty_str(family) for family in heldout_families
    ):
        raise ValueError("heldout_families phải chứa tên họ hợp lệ.")
    heldout_set = set(heldout_families)

    prepared = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        task_id = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        split = row.get("split")
        if not _is_nonempty_str(task_id) or not _is_nonempty_str(family):
            raise ValueError("id và family phải là str khác rỗng.")
        if not isinstance(expr, str):
            raise ValueError("expr phải là str.")
        if not isinstance(prompt, list) or not prompt or not all(isinstance(msg, dict) for msg in prompt):
            raise ValueError("prompt phải là danh sách message hợp lệ.")
        if split not in _VALID_SPLITS:
            raise ValueError("split không hợp lệ.")
        target_split = "heldout" if family in heldout_set else split
        if family not in heldout_set and target_split not in ("train_pool", "dev"):
            raise ValueError("Họ ngoài heldout_families phải có split train_pool hoặc dev.")
        fp = expr_fingerprint(expr)
        p_hash = prompt_hash(prompt)
        canonical_json = json.dumps(row, ensure_ascii=False, sort_keys=True)
        prepared.append((task_id, _SPLIT_PRIORITY[target_split], canonical_json, target_split, p_hash, fp, row))

    prepared.sort(key=lambda item: (item[0], item[1], item[2]))

    splits = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids = set()
    seen_prompts = set()
    seen_fps = set()
    for task_id, _, _, target_split, p_hash, fp, row in prepared:
        if task_id in seen_ids or p_hash in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(p_hash)
        seen_fps.add(fp)
        splits[target_split].append(row)
    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if type(p) not in (int, float) or not math.isfinite(p) or not (0.0 <= p <= 1.0):
        raise ValueError("p phải là số hữu hạn trong [0, 1].")
    if type(G) is not int or G < 1:
        raise ValueError("G phải là int ít nhất 1.")
    p_float = float(p)
    return float(p_float ** G + (1.0 - p_float) ** G)


def _validate_passrates(passrates: list[dict]) -> dict[str, dict]:
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list.")
    by_id = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrate phải là dict.")
        task_id = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not _is_nonempty_str(task_id) or not _is_nonempty_str(family):
            raise ValueError("id và family phải là str khác rỗng.")
        if task_id in by_id:
            raise ValueError(f"Trùng id trong passrates: {task_id}")
        if type(c) is not int or not (0 <= c <= 8):
            raise ValueError("c phải là int từ 0 đến 8.")
        if "n" in row and (type(row["n"]) is not int or row["n"] != 8):
            raise ValueError("n nếu có phải bằng 8.")
        by_id[task_id] = row
    return by_id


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
    if type(n) is not int or n < 0:
        raise ValueError("n phải là int không âm.")
    if type(lo) is not int or type(hi) is not int or not (0 <= lo <= hi <= 8):
        raise ValueError("lo và hi phải là int thỏa 0 <= lo <= hi <= 8.")
    if type(per_family) is not bool:
        raise ValueError("per_family phải là bool.")
    _validate_passrates(passrates)

    eligible = sorted(
        (row for row in passrates if lo <= row["c"] <= hi),
        key=lambda row: (abs(row["c"] - 4), row["id"]),
    )
    if len(eligible) < n:
        raise ValueError("Không đủ số dòng đạt điều kiện.")
    if n == 0:
        return []
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    buckets: dict[str, list[str]] = {}
    for row in eligible:
        buckets.setdefault(row["family"], []).append(row["id"])
    family_names = sorted(buckets)
    indices = {family: 0 for family in family_names}
    selected = []
    while len(selected) < n:
        for family in family_names:
            idx = indices[family]
            if idx < len(buckets[family]):
                selected.append(buckets[family][idx])
                indices[family] = idx + 1
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    by_id = _validate_passrates(passrates)
    if type(G) is not int or G < 1:
        raise ValueError("G phải là int ít nhất 1.")
    if not isinstance(ids, list):
        raise ValueError("ids phải là list.")
    seen = set()
    total = 0.0
    for task_id in ids:
        if not isinstance(task_id, str) or task_id in seen or task_id not in by_id:
            raise ValueError(f"ID không hợp lệ, thiếu hoặc bị lặp: {task_id}")
        seen.add(task_id)
        total += zero_std_prob(by_id[task_id]["c"] / 8.0, G)
    return 0.0 if not ids else total / len(ids)
