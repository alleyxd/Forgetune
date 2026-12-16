import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from forgetune import data  # noqa: E402
from forgetune.evaluate import norm  # noqa: E402


class FakeTok:
    eos_token = "</s>"

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        body = "".join(f"<{m['role']}>{m['content']}" for m in msgs)
        return body + ("<assistant>" if add_generation_prompt else "")


def write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return str(path)


def test_prompt_completion_rows(tmp_path):
    src = write_jsonl(tmp_path / "d.jsonl", [{"prompt": "2+2?", "completion": "4"}])
    ds = data.to_sft(data.read(src), FakeTok(), system="Be brief.")
    assert ds[0] == {"prompt": "<system>Be brief.<user>2+2?<assistant>", "completion": "4</s>"}


def test_messages_rows_use_last_assistant_turn(tmp_path):
    src = write_jsonl(tmp_path / "d.jsonl", [{"messages": [{"role": "user", "content": "hi"},
                                                           {"role": "assistant", "content": "hello"}]}])
    ds = data.to_sft(data.read(src), FakeTok())
    assert ds[0]["prompt"] == "<user>hi<assistant>" and ds[0]["completion"] == "hello</s>"


def test_messages_rows_keep_system_and_earlier_turns(tmp_path):
    msgs = [{"role": "system", "content": "Answer in SQL."}, {"role": "user", "content": "all users"},
            {"role": "assistant", "content": "select * from users"}, {"role": "user", "content": "only names"},
            {"role": "assistant", "content": "select name from users"}]
    src = write_jsonl(tmp_path / "d.jsonl", [{"messages": msgs}])
    ds = data.to_sft(data.read(src), FakeTok(), system="Be brief.")
    assert ds[0]["prompt"] == ("<system>Answer in SQL.<user>all users<assistant>select * from users"
                               "<user>only names<assistant>")
    assert ds[0]["completion"] == "select name from users</s>"


def test_preference_rows(tmp_path):
    src = write_jsonl(tmp_path / "d.jsonl", [{"prompt": "q", "chosen": "good", "rejected": "bad"}])
    ds = data.to_dpo(data.read(src), FakeTok())
    assert ds[0] == {"prompt": "<user>q<assistant>", "chosen": "good</s>", "rejected": "bad</s>"}


def test_limit(tmp_path):
    src = write_jsonl(tmp_path / "d.jsonl", [{"prompt": str(i), "completion": "x"} for i in range(10)])
    assert len(data.read(src, limit=3)) == 3


@pytest.mark.parametrize("a,b", [
    ("SELECT a FROM t WHERE x = 'Athens';", 'SELECT a FROM t WHERE x = "athens"'),
    ("```sql\nSELECT  a\nFROM t```", "SELECT a FROM t"),
])
def test_sql_normalisation(a, b):
    assert norm(a) == norm(b)


def test_check_finds_problems_and_leaks(tmp_path):
    from forgetune.check import check, failed
    train = write_jsonl(tmp_path / "train.jsonl", [
        {"prompt": "2+2?", "completion": "4"},
        {"prompt": "2 + 2?", "completion": "4"},
        {"prompt": "capital of France?", "completion": "Paris"},
        {"prompt": "capital of france?", "completion": "Lyon"},
        {"prompt": "empty", "completion": ""},
        {"prompt": "pick", "chosen": "a", "rejected": "a"},
        {"text": "no recognised fields"},
    ])
    test = write_jsonl(tmp_path / "test.jsonl", [{"prompt": "Capital of France?", "completion": "Paris"},
                                                 {"prompt": "3+3?", "completion": "6"}])
    r = check(train, against=test)
    assert r["problems"]["empty or missing target"]["rows"] == [4]
    assert r["problems"]["chosen equals rejected"]["rows"] == [5]
    assert r["problems"]["unrecognised format"]["rows"] == [6]
    assert r["prompts_with_different_targets"] == 1
    assert r["overlap_with_test"]["rows"] == [0]
    assert failed(r)


def test_check_passes_clean_data(tmp_path):
    from forgetune.check import check, failed
    train = write_jsonl(tmp_path / "train.jsonl", [{"prompt": "a?", "completion": "b"},
                                                   {"messages": [{"role": "user", "content": "c?"},
                                                                 {"role": "assistant", "content": "d"}]}])
    r = check(train)
    assert not failed(r) and r["kinds"] == {"sft": 2} and r["length"]["unit"] == "chars"


def test_mixed_formats_in_one_file(tmp_path):
    src = write_jsonl(tmp_path / "d.jsonl", [
        {"prompt": "2+2?", "completion": "4"},
        {"messages": [{"role": "user", "content": "3+3?"}, {"role": "assistant", "content": "6"}]},
    ])
    ds = data.to_sft(data.read(src), FakeTok())
    assert [r["completion"] for r in ds] == ["4</s>", "6</s>"]


def test_compare_counts_fixed_and_broken(tmp_path):
    from forgetune.compare import compare
    rows = lambda oks: [{"prompt": f"q{i}", "gold": "x", "pred": "x" if ok else "y", "ok": ok} for i, ok in enumerate(oks)]
    (tmp_path / "a.json").write_text(json.dumps({"rows": rows([True, False, False, True])}))
    (tmp_path / "b.json").write_text(json.dumps({"rows": rows([True, True, True, False]) + [{"prompt": "extra", "gold": "x", "pred": "x", "ok": True}]}))
    r = compare(str(tmp_path / "a.json"), str(tmp_path / "b.json"))
    assert (r["compared"], r["fixed"], r["broken"], r["only_in_after"]) == (4, 2, 1, 1)
    assert (r["accuracy_before"], r["accuracy_after"]) == (0.5, 0.75)
    assert r["examples_broken"][0]["prompt"] == "q3"


def test_eval_rows_accept_messages_and_prompt_rows(tmp_path):
    src = write_jsonl(tmp_path / "test.jsonl", [
        {"prompt": "2+2?", "completion": "4"},
        {"messages": [{"role": "system", "content": "Answer in SQL."},
                      {"role": "user", "content": "all users"},
                      {"role": "assistant", "content": "SELECT * FROM users"}]},
    ])
    rows = data.to_eval(data.read(src), FakeTok(), system="Be brief.")
    assert rows[0] == {"prompt": "2+2?", "text": "<system>Be brief.<user>2+2?<assistant>", "gold": "4"}
    assert rows[1]["text"] == "<system>Answer in SQL.<user>all users<assistant>"
    assert rows[1]["gold"] == "SELECT * FROM users"
    assert rows[1]["prompt"] == "system: Answer in SQL.\nuser: all users"
