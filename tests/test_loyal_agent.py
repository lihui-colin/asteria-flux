"""Tests for multi-step tool use in isolated, in-memory BFCL environments."""
import pytest


def _routing_sample(uid="sample", *, ask=False):
    import hashlib
    from tools.loyal.overlap import normalized

    question = "Track package AB-352, please." if not ask else "Track the package for me."
    messages = [dict(role="user", content=question)]
    if ask:
        messages.extend([dict(role="assistant", content="What is the tracking code?"),
                         dict(role="user", content="AB-352")])
    call = dict(name="track", arguments={"code": "AB-352"})
    messages.extend([dict(role="assistant", content="", tool_calls=[dict(function=call)]),
                     dict(role="tool", content="Secret observation")])
    schema = dict(type="object", properties={"code": dict(type="string")}, required=["code"])
    record = dict(uid=uid, toolset_sha256=hashlib.sha256(normalized("track")).hexdigest(),
                  prompt_sha256=hashlib.sha256(normalized("\n".join(
                      m["content"] for m in messages if m["role"] == "user"))).hexdigest())
    return dict(id=record, messages=messages, tools=[dict(function=dict(name="track", parameters=schema))],
                group="tool_plain", thinking=False)


def test_available_command_cases_swap_one_tool_without_changing_the_user_or_guessing_arguments():
    from copy import deepcopy
    from tools.loyal.availability_data import example

    row = _routing_sample()
    assert example(row, available=False) is None
    row["tools"].append(dict(function=dict(name="quote", parameters=dict(type="object", properties={}))))
    original = deepcopy(row)
    positive, negative = [example(row, available=b) for b in (True, False)]
    assert row == original and positive["messages"][0] == negative["messages"][0]
    assert "AB-352" in positive["messages"][0]["content"] and "track" in positive["messages"][0]["content"]
    assert len(negative["messages"]) == len(positive["messages"]) == 2
    assert positive["tools"] == row["tools"][:1] and negative["tools"] == row["tools"][1:]
    assert positive["messages"][1]["tool_calls"] == row["messages"][1]["tool_calls"]
    assert "tool_calls" not in negative["messages"][1] and "track" in negative["messages"][1]["content"]
    assert "Secret observation" not in str(negative) and "Secret observation" not in str(positive)
    row["messages"][1]["tool_calls"][0]["function"]["arguments"]["sender"] = "missing"
    assert example(row, available=True) is None


def test_availability_records_replay_calls_and_non_calls_with_the_original_chat_template(tmp_path):
    import hashlib
    import json
    import os
    from pathlib import Path

    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from asteria_flux.models.qwen3_5.tokenization_hf import HFTokenizer
    from tools.loyal.availability_data import render
    from tools.loyal.focus_data import _portion
    from tools.loyal.overlap import normalized
    from tools.loyal.routing_data import audit_routing

    if "ASTERIA_QWEN_HF" not in os.environ:
        pytest.skip("Requires Qwen HF tokenizer and chat template")
    tok = HFTokenizer(Path(os.environ["ASTERIA_QWEN_HF"]))
    chat = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                       autoescape=False).from_string(tok.chat_template)
    names = [f"command{i}" for i in range(60) if _portion(normalized(f"command{i}")) == "train"]
    names = next([names[0], k] for k in names[1:] if _portion(normalized("\n".join(sorted([names[0], k])))) == "train")
    for available in (True, False):
        uid = next(str(i) for i in range(128)
                   if (hashlib.sha256(f"availability/{i}".encode()).digest()[0] < 128) == available)
        row = _routing_sample(uid)
        row["tools"][0]["function"]["name"] = row["messages"][1]["tool_calls"][0]["function"]["name"] = names[0]
        row["tools"].append(dict(function=dict(name=names[1], parameters=dict(type="object", properties={}))))
        row["id"]["toolset_sha256"] = hashlib.sha256(normalized("\n".join(sorted(names)))).hexdigest()
        tokens, labels, record = render(row, tok, chat, 0)
        assert record["source_toolset_sha256"] == row["id"]["toolset_sha256"]
        assert record["toolset_sha256"] == hashlib.sha256(normalized(names[int(not available)])).hexdigest()
        assert record["actions"] == int(available) and record["observations"] == 0
        assert bool(np.any(labels == 4)) == available
        assert bool(np.any(labels == 5)) != available
        assert labels[-1] == 0 and tokens[-1] == 0 and len(tokens) == len(labels)
        assert "Secret observation" not in tok.decode(tokens[:-1], skip_special_tokens=False)
        raw = json.loads(json.dumps(row["messages"]))
        raw[1]["tool_calls"][0]["function"]["arguments"] = json.dumps({"code": "AB-352"})
        raw += [*raw[1:], dict(role="assistant", content="Done.")]
        source = tmp_path / "tools.parquet"
        pq.write_table(pa.Table.from_pylist([dict(uuid=uid, reasoning="off", messages=raw,
                                                  metadata=json.dumps({"tools": row["tools"]}))]), source)
        docs = [dict(split="train", group="availability", id=record, row=0, start=0, end=len(tokens))]
        args = (source, hashlib.sha256(source.read_bytes()).hexdigest(), docs, np.asarray([tokens]),
                np.asarray([labels]), 41, tok, chat, 0)
        result = audit_routing(*args, group="availability")
        assert result["actions"] == {("call" if available else "unavailable"): 1}
        record["source_toolset_sha256"] = record["toolset_sha256"]
        with pytest.raises(ValueError):
            audit_routing(*args, group="availability")


def test_routing_examples_use_the_recorded_first_move_without_leaking_later_values():
    import json
    from tools.loyal.routing_data import exercise

    for ask in (False, True):
        row = _routing_sample(ask=ask)
        example = exercise(row)
        assert example == exercise(row)
        question, answer = (m["content"] for m in example["messages"])
        assert "Secret observation" not in question and "Secret observation" not in answer
        assert "Track" in question and "track" in question
        assert (answer in "ABCD" and len(answer) == 1)
        selected = example["choices"]["ABCD".index(answer)]
        assert len(set(example["choices"])) == 4
        assert all(f"{k}) {v}" in question for k, v in zip("ABCD", example["choices"]))
        if ask:
            assert example["action"] == "ask" and "AB-352" not in question
            assert selected == row["messages"][1]["content"]
        else:
            assert example["action"] == "call"
            assert json.loads(selected) == row["messages"][1]["tool_calls"][0]["function"]
    assert len({exercise(_routing_sample(str(i)))["messages"][1]["content"] for i in range(40)}) == 4


def test_routing_skips_unverifiable_parameters_duplicate_calls_and_nonquestions():
    from tools.loyal.routing_data import exercise

    row = _routing_sample()
    row["messages"][0]["content"] = "Track package AB-3527, please."
    assert exercise(row) is None
    row = _routing_sample()
    row["messages"][1]["tool_calls"] *= 2
    assert exercise(row) is None
    row = _routing_sample(ask=True)
    row["messages"][1]["content"] = "Tracking started."
    assert exercise(row) is None
    row = _routing_sample(ask=True)
    row["messages"][2]["content"] = "I don't know."
    assert exercise(row) is None
    row = _routing_sample(ask=True)
    row["messages"][0]["content"] += " AB-352"
    assert exercise(row) is None


def test_routing_omission_changes_only_the_customer_text_and_the_decision():
    from tools.loyal.routing_data import exercise

    row = _routing_sample()
    full, masked = exercise(row), exercise(row, omit=True)
    assert full["choices"] == masked["choices"]
    assert full["action"] == "call" and masked["action"] == "omit"
    assert full["messages"][1] != masked["messages"][1]
    selected = masked["choices"]["ABCD".index(masked["messages"][1]["content"])]
    assert selected.endswith("?") and "code" in selected
    question = masked["messages"][0]["content"]
    assert "AB-352" not in question.split("Customer\n")[1].split("\nA)")[0]
    assert exercise(_routing_sample(ask=True), omit=True) == exercise(_routing_sample(ask=True))
    assert row["messages"][0]["content"] == "Track package AB-352, please."


def test_routing_reconstructs_tokens_and_next_token_labels_from_the_training_partition(tmp_path):
    import hashlib
    import json
    from types import SimpleNamespace
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tools.loyal.focus_data import _portion
    from tools.loyal.overlap import normalized
    from tools.loyal.routing_data import audit_routing, render

    name = next(f"track{i}" for i in range(20) if _portion(normalized(f"track{i}")) == "train")
    row = _routing_sample()
    row["tools"][0]["function"]["name"] = name
    row["id"]["toolset_sha256"] = hashlib.sha256(normalized(name)).hexdigest()
    row["messages"][1]["tool_calls"][0]["function"]["name"] = name
    row["messages"] += [*row["messages"][1:], dict(role="assistant", content="Done.")]
    raw = json.loads(json.dumps(row["messages"]))
    for m in raw:
        for entry in m.get("tool_calls", []):
            entry["function"]["arguments"] = json.dumps(entry["function"]["arguments"])
    path = tmp_path / "source.parquet"
    pq.write_table(pa.Table.from_pylist([dict(uuid=row["id"]["uid"], reasoning="off", messages=raw,
                                              metadata=json.dumps({"tools": row["tools"]}))]), path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()

    def encode(text, **kwargs):
        return SimpleNamespace(ids=list(map(ord, text)), offsets=[(i, i+1) for i in range(len(text))])

    def template(messages, **kwargs):
        return ("<|im_start|>user\n" + messages[0]["content"] + "<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\n" + messages[1]["content"] + "<|im_end|>\n")

    tok = SimpleNamespace(specials={}, backend=SimpleNamespace(encode=encode))
    chat = SimpleNamespace(render=template)
    ids, labels, record = render(row, tok, chat, 0)
    assert record["uid"] == row["id"]["uid"] and record["actions"] == record["observations"] == 0
    assert record["letter"] == chr(ids[np.flatnonzero(labels == 5).item() + 1])
    assert not (labels == 4).any()
    docs = [dict(split="train", group="routing", id=record, row=0, start=0, end=len(ids))]

    def audit(x=np.asarray([ids]), y=np.asarray([labels]), expected=sha):
        return audit_routing(path, expected, docs, x, y, 41, tok, chat, 0)

    assert audit()["verified_ids"] == 1
    for bad in (dict(x=np.asarray([ids])+1), dict(y=np.asarray([labels])+1), dict(expected="0"*64)):
        with pytest.raises(ValueError):
            audit(**bad)
    record["letter"] = "Z"
    with pytest.raises(ValueError):
        audit()


def test_typed_training_uses_real_booleans_and_changes_only_field_documentation():
    from copy import deepcopy
    from tools.loyal.typed_data import boolean_actions, describe_flags, stratified

    props = {"opt_in": {"type": "boolean", "description": "Allow updates."},
             "value": {"type": "string", "description": "Input string"}}
    tools = [{"type": "function", "function": {"name": "set", "parameters": {"properties": props}}}]

    def event(value, label="x"):
        return {"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": "set", "arguments": dict(opt_in=value, value=label)}}]}

    history = [event(False), event(True)]
    original = deepcopy((history, tools))
    assert boolean_actions(history, tools) == [("set", "opt_in", False), ("set", "opt_in", True)]
    assert not boolean_actions([event("false")], tools)
    assert not boolean_actions([event(1)], tools)
    assert not boolean_actions([event(True, "false")], tools)
    altered = describe_flags(tools, "sdk")
    new = altered[0]["function"]["parameters"]["properties"]
    assert "True" in new["opt_in"]["description"] and "False" in new["opt_in"]["description"]
    assert new["opt_in"]["description"].startswith("Allow updates.")
    assert new["value"] == props["value"] and new["opt_in"]["type"] == "boolean"
    assert (history, tools) == original
    assert describe_flags(tools, "original") == original[1]
    with pytest.raises(ValueError):
        describe_flags(tools, "bad")
    ordered = list(stratified([("a", [True]), ("b", [True]), ("c", [False]), ("d", [False, True])]))
    assert ordered == ["d", "c", "a", "b"]


def test_typed_action_audit_checks_lowercase_xml_and_preserves_boolean_identity():
    from tools.loyal.typed_data import check_actions

    methods = [{"function": {"name": "set", "parameters": {"properties": {
        "opt_in": {"type": "boolean"}, "label": {"type": "string"}}}}}]
    xml = ("<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>\n<function=set>\n"
           "<parameter=label>\nFalse\n</parameter>\n<parameter=opt_in>\nfalse\n</parameter>\n"
           "</function>\n</tool_call><|im_end|>\n")
    expected = [("set", "opt_in", False)]
    check_actions(xml, methods, expected)
    for x in ("False", "true", "0", "null"):
        with pytest.raises(ValueError):
            check_actions(xml.replace("false", x), methods, expected)
    with pytest.raises(ValueError):
        check_actions(xml + xml, methods, expected)


def test_typed_packing_uses_the_smallest_local_reordering_that_avoids_empty_space():
    import numpy as np
    from tools.loyal.typed_data import pack_records

    records = [([i]*n, np.zeros(n, dtype=np.uint8), dict(uid=i)) for i, n in enumerate((4, 4, 6, 6), 1)]
    bucket, window = pack_records(records, 2, 10, 0)
    assert window == 4 and bucket.used.tolist() == [10, 10]
    assert [d["id"]["uid"] for d in bucket.docs] == [3, 4, 1, 2]
    ordered = records[::2]+records[1::2]
    bucket, window = pack_records(ordered, 2, 10, 0)
    assert window == 1 and [d["id"]["uid"] for d in bucket.docs] == [1, 3, 2, 4]
    with pytest.raises(ValueError, match="Insufficient"):
        pack_records(records[:1], 2, 10, 0)


def test_typed_examples_are_restricted_to_pinned_train_records_and_unchanged_toolsets(tmp_path):
    import hashlib
    import json
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tools.loyal.focus_data import _portion
    from tools.loyal.overlap import normalized
    from tools.loyal.typed_data import candidates

    names = [f"change_lights_{i}" for i in range(500)]
    train, dev = [next(n for n in names if _portion(normalized(n)) == split) for split in ("train", "dev")]

    def item(uid, name):
        params = dict(type="object", properties=dict(on=dict(type="boolean")), required=["on"])
        methods = [dict(type="function", function=dict(name=name, parameters=params))]

        def toggle(flag):
            call = dict(function=dict(name=name, arguments=json.dumps({"on": flag})))
            return [dict(role="assistant", content="", tool_calls=[call]), dict(role="tool", content="OK")]
        messages = [dict(role="user", content="Test the lights for a moment and turn them off."),
                    *toggle(True), *toggle(False), dict(role="assistant", content="Done.")]
        return dict(uuid=uid, metadata=json.dumps({"tools": methods}), reasoning="off", messages=messages)

    source = tmp_path / "tools.parquet"
    pq.write_table(pa.Table.from_pylist([item("one", train), item("two", dev), item("three", train)]), source)
    uid = "one"
    original = dict(uid=uid, toolset_sha256=hashlib.sha256(normalized(train)).hexdigest(),
                    prompt_sha256=hashlib.sha256(normalized("Test the lights for a moment and turn them off.")).hexdigest())
    rows = list(candidates(source, [(original, "tool_plain")], 41))
    assert len(rows) == 1
    assert rows[0]["id"]["uid"] == uid
    assert rows[0]["actions"] == [(train, "on", True), (train, "on", False)]
    for bad, kind in ((dict(original, uid="two", toolset_sha256=hashlib.sha256(normalized(dev)).hexdigest()),
                       "tool_plain"), (dict(original, uid="missing"), "tool_plain"),
                      (dict(original, toolset_sha256="0"*64), "tool_plain"),
                      (dict(original, prompt_sha256="0"*64), "tool_plain"), (original, "tool_think")):
        with pytest.raises(ValueError):
            list(candidates(source, [(bad, kind)], 41))

    from types import SimpleNamespace
    import numpy as np
    from tools.loyal.typed_data import audit_typed, render_record

    class Template:
        @staticmethod
        def render(messages, tools, **kwargs):
            text = json.dumps(tools)
            for message in messages:
                if message["role"] == "assistant":
                    text += "<|im_start|>assistant\n<think>\n\n</think>\n\n"
                    for call in message.get("tool_calls", []):
                        flag = str(call["function"]["arguments"]["on"]).lower()
                        text += (f"<tool_call>\n<function={train}>\n<parameter=on>\n{flag}\n"
                                 "</parameter>\n</function>\n</tool_call>")
                    text += message["content"]+"<|im_end|>\n"
            return text

    def encode(text, **kwargs):
        return SimpleNamespace(ids=list(map(ord, text)), offsets=[(i, i+1) for i in range(len(text))])

    tok = SimpleNamespace(specials={}, backend=SimpleNamespace(encode=encode))
    tokens, labels, record = render_record(rows[0], tok, Template(), 0)
    docs = [dict(split="train", group="tool_plain", row=0, start=0, end=len(tokens), id=record)]
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    inputs, targets = np.asarray([tokens]), np.asarray([labels])

    def audit(x=inputs, y=targets, sha=digest):
        return audit_typed(source, sha, docs, x, y, 41, tok, Template(), 0)

    assert audit()["by_note"][record["note"]] == {"documents": 1, "true": 1, "false": 1}
    for bad in (dict(x=inputs+1), dict(y=targets+1), dict(sha="0"*64)):
        with pytest.raises(ValueError):
            audit(**bad)
    record["false"] = 0
    with pytest.raises(ValueError):
        audit()


def test_combined_practice_checks_concurrent_constraints_and_preserves_input():
    from tools.loyal.compose_data import compose_dialogue, verify_pair

    prompt = "How can a class care for a small garden at school?"
    answer = ("Give each group a single garden bed and a regular watering day.\n\n"
              "Let the students choose the vegetables they want to grow.")
    messages = [dict(role="user", content=prompt), dict(role="assistant", content=answer)]
    for shape in ("letter", "quote", "bullets", "paragraphs"):
        seen = set()
        for variant in range(8):
            pair = compose_dialogue(messages, shape, variant)
            question, reply = [m["content"] for m in pair]
            assert prompt in question
            checks = verify_pair(pair, shape, variant)
            assert shape in checks and len(checks) >= 2
            seen.update(checks)
            if shape == "letter":
                assert "[recipient]" in reply and "[sender]" in reply and "," not in reply
                wrong = reply.replace("[sender]", "Myself")
            elif shape == "quote":
                assert reply[0] == reply[-1] == '"' and (reply.isupper() or reply.islower())
                wrong = reply[:-1]
            elif shape == "bullets":
                assert len(reply.splitlines()) == 2 and all(x.startswith("* ") for x in reply.splitlines())
                wrong = reply.replace("* ", "", 1)
            else:
                assert len(reply.split("\n\n")) == 2
                wrong = reply.replace("\n\n", " ")
            for bad in (wrong, reply.swapcase() if "no_comma" not in checks else reply.replace(" ", ", ", 1)):
                with pytest.raises(ValueError):
                    verify_pair([pair[0], dict(pair[1], content=bad)], shape, variant)
            with pytest.raises(ValueError):
                verify_pair([messages[0], pair[1]], shape, variant)
        assert "word_limit" in seen
    assert messages[1]["content"] == answer
    assert compose_dialogue([dict(messages[0], content="Format as JSON"), messages[1]], "letter", 0) is None
    assert compose_dialogue([messages[0], dict(messages[1], content="There are 1,200 beds.")], "letter", 0) is None
    assert compose_dialogue([messages[0], dict(messages[1], content=answer.split("\n\n")[0])],
                            "bullets", 0) is None


def test_combined_training_cycles_through_available_layouts_after_row_exclusion():
    from tools.loyal.compose_data import interleave

    records = [(f"ultrachat-{i}", i) for i in (3, 11, 0, 19, 8, 4, 12, 6, 16)]
    rows = list(interleave(iter(records), {"ultrachat-0", "ultrachat-12"}))
    assert [i for _, i in rows] == [8, 3, 4, 6, 16, 11, 19]
    assert list(interleave(iter([]), set())) == []


def test_combined_practice_audits_the_source_and_reencoded_tokens(tmp_path):
    from types import SimpleNamespace
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tools.loyal.compose_data import audit_composed, compose_dialogue, layout

    source = tmp_path / "ultrachat.parquet"
    raw = [dict(role="user", content="How can a school build a community garden?"),
           dict(role="assistant", content="Have your students select the crops they would like to grow.")]
    pq.write_table(pa.Table.from_pylist([{"messages": raw}, {"messages": raw}]), source)
    q, a = (m["content"] for m in compose_dialogue(raw, *layout(1)))
    text = (f"<|im_start|>user\n{q}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n{a}<|im_end|>\n")
    record = dict(group="composed", split="train", id=dict(uid="ultrachat-1"), row=0, start=0, end=2)
    tok = SimpleNamespace(decode=lambda ids, **kwargs: text, encode=lambda inp, **kwargs: SimpleNamespace(ids=[9]))
    ids = np.array([[9, 0]])
    stats = audit_composed(source, 1, [record], ids, tok)
    assert stats["verified_ids"] == stats["conditions"]["letter"] == 1
    for case in ([record, record], [dict(record, split="test")], [dict(record, id=dict(uid="ultrachat-0"))],
                 [record, dict(record, group="lower")], [dict(record, id=dict(uid="ultrachat-2"))]):
        with pytest.raises(ValueError):
            audit_composed(source, 1, case, ids, tok)
    with pytest.raises(ValueError):
        audit_composed(source, 1, [record], ids+1, tok)
    text = text.replace("crops", "apples")
    with pytest.raises(ValueError):
        audit_composed(source, 1, [record], ids, tok)


def test_language_practice_uses_matching_native_questions_and_verified_answers():
    from tools.loyal.language_data import language_dialogue

    row = dict(language="Spanish", language_code="spa",
               inputs="¿Por qué es importante proteger los bosques que quedan en nuestro país?",
               targets="Los bosques albergan muchas especies y ayudan a proteger las fuentes de agua del país.")
    prompted = language_dialogue(row, 0)
    assert row["inputs"] in prompted[0]["content"] and "Spanish" in prompted[0]["content"]
    assert prompted[1] == {"role": "assistant", "content": row["targets"]}
    card = language_dialogue(row, 1)
    assert row["inputs"] not in card[0]["content"] and "Spanish" in card[0]["content"]
    assert card[1]["content"] == row["inputs"] + "\n\n" + row["targets"]
    for bad in [dict(language="English"), dict(inputs=""), dict(targets=row["targets"]+"<|im_end|>"),
                dict(targets="These forests protect many local species as well as the country's water supply.")]:
        assert language_dialogue(row | bad, 0) is None


def test_language_training_interleaves_sources_and_rejects_a_changed_target(tmp_path):
    import hashlib
    import unicodedata
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer, models
    from tools.loyal.language_data import audit_languages, language_records, verify_dialogue

    first = dict(language="Spanish", inputs="¿Por qué es importante proteger los bosques de nuestro país?",
                 targets="Los bosques albergan muchas especies y ayudan a proteger las fuentes de agua del país.")
    second = dict(language="French", inputs="Pourquoi faut-il protéger les forêts de notre pays ?",
                  targets="Les forêts abritent de nombreuses espèces et contribuent à protéger les sources du pays.")
    source = tmp_path / "train.parquet"
    pq.write_table(pa.Table.from_pylist([first, dict(first, inputs="¿Cómo podemos mejorar los parques naturales?"),
                                        second, first]), source)
    examples = list(language_records(source))
    assert len(examples) == 3
    assert {key for key, _ in examples[:2]} == {"aya-train-0", "aya-train-2"}
    text = ("<|im_start|>user\n" + first["inputs"] + "\nPlease answer in Spanish.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n" + first["targets"] + "<|im_end|>\n")
    verify_dialogue(first, 0, text)
    # The model tokenizer normalizes canonically equivalent code points before encoding.
    decomposed = dict(first, targets=unicodedata.normalize("NFD", first["targets"]))
    assert decomposed["targets"] != first["targets"]
    verify_dialogue(decomposed, 0, text)
    for corrupt in (text.replace("Spanish", "Italian"), text.replace("país.", "bosque."), text + "x"):
        with pytest.raises(ValueError):
            verify_dialogue(first, 0, corrupt)
    tokenizer = Tokenizer(models.WordLevel({text: 0}))
    labels = np.array([[0, 1]], dtype=np.int32)
    doc = dict(group="language", split="train", id={"uid": "aya-train-0"}, row=0, start=0, end=2)
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    assert audit_languages(source, sha, [doc], labels, tokenizer)["by_language"] == {"Spanish": 1}
    for wrong in [dict(doc, split="test"), dict(doc, id={"uid": "aya-train-1"}),
                  dict(doc, id={"uid": "aya-test-0"}), dict(doc, id={"uid": "aya-train-4"})]:
        with pytest.raises(ValueError):
            audit_languages(source, sha, [wrong], labels, tokenizer)
    with pytest.raises(ValueError):
        audit_languages(source, "0"*64, [doc], labels, tokenizer)


def test_language_mix_preserves_all_other_training_rows_and_target_masks():
    import numpy as np
    from tools.loyal.language_data import changed_rows

    ids = np.array([[1, 2], [3, 4], [5, 6]])
    labels = np.array([[1, 0], [4, 0], [3, 0]])
    kind = np.array(["constraints", "math", "constraints"])
    before = ids, labels, kind
    updated = ids.copy()
    updated[2] = [7, 8]
    new = np.array(["constraints", "math", "language"])
    assert changed_rows(before, (updated, labels, new)) == [2]
    mixed = np.array(["constraints", "math", "composed"])
    assert changed_rows(before, (updated, labels, mixed), replacement="composed") == [2]
    names = np.array(["constraints", "math", "tool_think"])
    plain = np.array(["constraints", "math", "tool_plain"])
    routing = np.array(["constraints", "math", "routing"])
    old = np.array(["constraints", "math", "math"])
    assert changed_rows((ids, labels, old), (updated, labels, routing), replacement="routing") == [2]
    availability = np.array(["constraints", "math", "availability"])
    assert changed_rows((ids, labels, old), (updated, labels, availability), replacement="availability") == [2]
    with pytest.raises(ValueError):
        changed_rows((ids, labels, old), (updated, labels, routing), replacement="availability")
    with pytest.raises(ValueError):
        changed_rows(before, (updated, labels, routing), replacement="routing")
    assert changed_rows((ids, labels, names), (updated, labels, names), replacement="typed") == [2]
    for bad in ((updated, labels, plain), (updated+1, labels, names), (updated, labels+1, names)):
        with pytest.raises(ValueError):
            changed_rows((ids, labels, names), bad, replacement="typed")
    with pytest.raises(ValueError):
        changed_rows(before, (updated, labels, mixed))
    with pytest.raises(ValueError):
        changed_rows(before, (updated, labels, mixed), replacement="unknown")
    for bad in ((ids, labels, new), (updated, labels, kind), (updated, labels+1, new),
                (updated, labels, np.array(["constraints", "language", "language"]))):
        with pytest.raises(ValueError):
            changed_rows(before, bad)


def test_composed_comparison_tracks_batches_removed_by_the_independent_overlap_audit(tmp_path):
    import hashlib
    import json
    import numpy as np
    from tools.loyal.language_data import compare_pools

    a, b = tmp_path / "original", tmp_path / "modified"
    for d, omit in ((a, []), (b, [1])):
        d.mkdir()
        tokens = np.arange(40 * 3, dtype=np.int32).reshape(40, 3)
        origins = np.array(["constraints"] * 40)
        if d == b:
            origins[:32] = "composed"
            tokens[:32] += 1000
            (d / "documents.jsonl").write_text("".join(
                json.dumps(dict(group="composed", row=i, split="train", id=dict(uid=f"ultrachat-{i}"))) + "\n"
                for i in range(32)))
        np.save(d / "train.npy", tokens)
        np.save(d / "labels.npy", np.full(tokens.shape, 3, dtype=np.uint8))
        np.save(d / "origins.npy", origins)
        for name in ("dev.npz", "test.npz", "dev-labels.npz", "test-labels.npz"):
            (d / name).write_bytes(b"same")
        for task in ("full", "when", "agent"):
            matches = {"prompt": omit} if omit and task == "when" else {}
            audit = dict(train_tokens_sha256=hashlib.sha256(tokens).hexdigest(),
                         matching_rows=matches, complete_prompt_matches=list(matches))
            (d / f"overlap-{task}.json").write_text(json.dumps(audit))
    result = compare_pools(a, b, 17, replacement="composed")
    assert result["selected_composed_rows"] == list(range(2, 32))
    assert result["selection_change"]["only_original"] == [0]
    assert result["selection_change"]["only_modified"] == [34]
    assert result["selection_change"]["unchanged_training_rows"] == 2
    path = b / "overlap-when.json"
    audit = json.loads(path.read_text())
    audit["matching_rows"]["prompt"] = [33]
    path.write_text(json.dumps(audit))
    with pytest.raises(ValueError, match="unchanged"):
        compare_pools(a, b, 17, replacement="composed")


def test_format_practice_adds_a_consistent_constraint_to_an_intact_training_pair():
    from tools.loyal.format_data import format_dialogue

    messages = [{"role": "user", "content": "How do I store fresh basil?"},
                {"role": "assistant", "content": "Wash the leaves, then pat them dry.\n\nStore them in a jar."}]
    conversation = format_dialogue(messages, "no_comma", 0)
    assert conversation[0]["content"].startswith("How do I store fresh basil?")
    assert "comma" in conversation[0]["content"].lower()
    assert conversation[1]["content"] == "Wash the leaves then pat them dry.\n\nStore them in a jar."
    assert messages[1]["content"].startswith("Wash the leaves,")
    assert format_dialogue(messages[:1], "no_comma", 0) is None
    for answer in ("Use 1,000 leaves.", "Water, soil, sun, warmth, care, and time."):
        assert format_dialogue([messages[0], dict(messages[1], content=answer)], "no_comma", 0) is None
    conflicting = [dict(messages[0], content="Write a comma-separated list of herbs."), messages[1]]
    assert format_dialogue(conflicting, "no_comma", 0) is None


def test_case_and_paragraph_exercises_preserve_training_text_and_skip_ambiguous_targets():
    from tools.loyal.format_data import format_dialogue

    original = "The train leaves in ten minutes.\n\nPlease wait on the second platform."
    messages = [{"role": "user", "content": "When is the next train?"},
                {"role": "assistant", "content": original}]
    assert format_dialogue(messages, "upper", 1)[1]["content"].isupper()
    assert format_dialogue(messages, "lower", 2)[1]["content"].islower()
    question, answer = format_dialogue(messages, "paragraphs", 3)
    assert "2 paragraphs" in question["content"]
    assert answer["content"] == original
    for invalid in ("First\nNext", "First\n\n\nNext", "First\n\n* Example"):
        assert format_dialogue([messages[0], dict(messages[1], content=invalid)], "paragraphs", 3) is None


def test_practice_uses_only_unused_training_records_including_reader_prefetch(tmp_path):
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq

    from tools.loyal.format_data import practice_records

    # The general packer reads 64 records at a time and discards a partial tail per split.
    counts = dict(dev=2, test=65, train=1)
    (tmp_path / "blocks.json").write_text(json.dumps({"records_consumed": {"chat": counts, "math": counts}}))
    chats = [{"messages": [{"role": "user", "content": f"Tell me about garden plant {i}."},
                           {"role": "assistant", "content": "These plants grow in cooler weather. " * 5}]}
             for i in range(257)]
    pq.write_table(pa.Table.from_pylist(chats), tmp_path / "ultrachat.parquet")
    rows = list(practice_records(tmp_path, "upper"))
    assert len(rows) == 1 and rows[0][0] == "ultrachat-256"
    assert rows[0][1][1]["content"].isupper()
    math = [{"question": f"I have {i} stickers. I give one away. How many stickers are left?",
             "answer": f"I have {i} - 1 = <<{i}-1={i-1}>>{i-1} stickers.\n#### {i-1}"} for i in range(257)]
    pq.write_table(pa.Table.from_pylist(math), tmp_path / "gsm8k_train.parquet")
    rows = list(practice_records(tmp_path, "arithmetic"))
    assert len(rows) == 1 and rows[0][0] == "gsm8k-train-256"
    assert rows[0][1][1]["content"] == "I have 256 - 1 = 255 stickers.\n#### 255"


def test_format_curriculum_selects_whole_training_rows_and_keeps_padding_masked():
    import numpy as np

    from tools.loyal.focus_data import Bins
    from tools.loyal.format_data import select_rows

    original = Bins(3, 6, 0)
    for row in (3, 5, 7):
        assert original.push([row, row, row, 0], [1, 3, 0, 0], {"uid": str(row)})
    subset = select_rows(original, 2)
    assert [d["id"]["uid"] for d in subset.docs] == ["3", "5"]
    assert subset.tokens.tolist() == [[3, 3, 3, 0, 0, 0], [5, 5, 5, 0, 0, 0]]
    assert np.array_equal(subset.labels, [[1, 3, 0, 0, 0, 0], [1, 3, 0, 0, 0, 0]])
    assert subset.stats()["tokens"] == 8 and original.stats()["tokens"] == 12
    with pytest.raises(ValueError):
        select_rows(original, 4)


def test_format_training_metadata_is_bound_to_the_same_inputs_as_the_replay(tmp_path):
    import hashlib
    import json

    import numpy as np

    from tools.loyal.distill import focus_inputs

    ids = np.array([[3, 4, 5], [5, 2, 8]], dtype=np.int32)
    labels = np.array([[1, 3, 0], [3, 3, 0]], dtype=np.uint8)
    np.save(tmp_path / "labels.npy", labels)
    np.save(tmp_path / "origins.npy", np.array(["upper", "arithmetic"]))
    metadata = dict(train_tokens_sha256=hashlib.sha256(ids).hexdigest(),
                    labels_sha256=hashlib.sha256(labels).hexdigest(),
                    format_practice={"keep": {}, "add": {"upper": 1, "arithmetic": 1}})
    path = tmp_path / "blocks.json"
    path.write_text(json.dumps(metadata))
    _, profile = focus_inputs(tmp_path, ids, response_loss=True)
    assert profile["format_practice"] is True
    assert profile["format_blocks_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert profile["origins_sha256"] == hashlib.sha256((tmp_path / "origins.npy").read_bytes()).hexdigest()
    actual, ce = focus_inputs(tmp_path, ids, assistant_ce=True)
    assert np.array_equal(actual, labels) and ce["assistant_ce"]
    assert ce["loss_weights"] == profile["loss_weights"]
    assert ce["nll_fractions"] == (0., 0., 1., 1., 1., 1.)
    assert ce["format_blocks_sha256"] == profile["format_blocks_sha256"]
    for conflict in (dict(uniform_kl=True), dict(response_loss=True)):
        with pytest.raises(ValueError):
            focus_inputs(tmp_path, ids, assistant_ce=True, **conflict)
    np.save(tmp_path / "origins.npy", np.array(["lower", "arithmetic"]))
    with pytest.raises(ValueError, match="origins"):
        focus_inputs(tmp_path, ids, response_loss=True)
    plan = metadata["format_practice"]
    np.save(tmp_path / "origins.npy", np.array(["upper", "language"]))
    plan["add"] = {"upper": 1, "language": 1}
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="language"):
        focus_inputs(tmp_path, ids, response_loss=True)
    plan["language_sha256"] = "a"*64
    path.write_text(json.dumps(metadata))
    _, lang = focus_inputs(tmp_path, ids, response_loss=True)
    assert lang["language_practice"] is True and lang["language_sha256"] == "a"*64
    assert lang["format_blocks_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    np.save(tmp_path / "origins.npy", np.array(["composed", "language"]))
    plan["add"] = {"composed": 1, "language": 1}
    path.write_text(json.dumps(metadata))
    _, composed = focus_inputs(tmp_path, ids, response_loss=True)
    assert composed["composed_practice"] is True
    plan["typed_tools"] = {"source_sha256": "b"*64}
    path.write_text(json.dumps(metadata))
    _, typed = focus_inputs(tmp_path, ids, response_loss=True)
    assert typed["typed_tools"] is True and typed["typed_source_sha256"] == "b"*64
    np.save(tmp_path / "origins.npy", np.array(["composed", "language", "routing"]))
    plan["add"]["routing"] = 1
    other = np.vstack([ids, ids[:1]])
    other_labels = np.vstack([labels, labels[:1]])
    np.save(tmp_path / "labels.npy", other_labels)
    routed = dict(metadata, train_tokens_sha256=hashlib.sha256(other).hexdigest(),
                  labels_sha256=hashlib.sha256(other_labels).hexdigest())
    path.write_text(json.dumps(routed))
    with pytest.raises(ValueError, match="routing"):
        focus_inputs(tmp_path, other, response_loss=True)
    plan["routing"] = {"source_sha256": "c"*64}
    path.write_text(json.dumps(routed))
    with pytest.raises(ValueError, match="routing"):
        focus_inputs(tmp_path, other, response_loss=True)
    plan["routing"]["source_sha256"] = "b"*64
    path.write_text(json.dumps(routed))
    assert focus_inputs(tmp_path, other, response_loss=True)[1]["routing_practice"]
    del plan["routing"]
    del plan["add"]["routing"]
    np.save(tmp_path / "origins.npy", np.array(["composed", "language", "availability"]))
    plan["add"]["availability"] = 1
    plan["availability"] = {"source_sha256": "b"*64}
    path.write_text(json.dumps(routed))
    _, availability = focus_inputs(tmp_path, other, response_loss=True)
    assert availability["availability_practice"] and not availability.get("routing_practice")
    plan["availability"]["source_sha256"] = "c"*64
    path.write_text(json.dumps(routed))
    with pytest.raises(ValueError, match="availability"):
        focus_inputs(tmp_path, other, response_loss=True)
    del plan["availability"]
    np.save(tmp_path / "labels.npy", labels)
    np.save(tmp_path / "origins.npy", np.array(["upper", "language"]))
    plan["add"] = {"upper": 1, "language": 1}
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="composed"):
        focus_inputs(tmp_path, ids)
    del plan["typed_tools"]
    del plan["language_sha256"]
    np.save(tmp_path / "origins.npy", np.array(["composed", "upper"]))
    plan["add"] = {"composed": 1, "upper": 1}
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="language"):
        focus_inputs(tmp_path, ids, response_loss=True)


def test_decoded_exercises_reject_wrong_instruction_wrong_answer_or_record_boundary():
    from tools.loyal.format_data import audit_exercise

    template = ("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
                "<think>\n\n</think>\n\n{answer}<|im_end|>\n")
    samples = [
        ("upper", "Use only capital letters for the text.", "BASIL IS AN HERB.", "Basil is an herb."),
        ("lower", "Use lowercase throughout.", "basil is an herb.", "Basil is an herb."),
        ("no_comma", "Write the answer without commas.", "Basil and thyme.", "Basil, thyme."),
        ("paragraphs", "Answer in exactly 2 paragraphs. Leave a blank line between them.",
         "Use a spoon to mix it.\n\nThen fill a glass with it.", "One paragraph."),
        ("arithmetic", "Show the intermediate steps and mark your final number with ####.",
         "3 + 2 = 5\n#### 5", "3 + 2 = 5\n#### five")]
    for style, instruction, answer, wrong in samples:
        prompt = "Please help.\n" + instruction
        record = template.format(prompt=prompt, answer=answer)
        audit_exercise(style, record)
        for bad in (record * 2, template.format(prompt="Please help.", answer=answer),
                    template.format(prompt=prompt, answer=wrong)):
            with pytest.raises(ValueError):
                audit_exercise(style, bad)


def test_aime_requires_an_integer_box_in_the_final_response():
    from tools.loyal.arithmetic import grade_contest

    assert grade_contest(r"The answer is \boxed{073}.", "73") == (True, True)
    assert grade_contest(r"Try \boxed{1}. Therefore \boxed{70}.", "70") == (True, True)
    assert grade_contest(r"No box, just 73", "73") == (False, True)
    assert grade_contest(r"\boxed{115}", "15") == (False, False)
    assert grade_contest(r"\boxed{73}", "73", stopped=True) == (False, False)
    assert grade_contest("", "73") == (False, False)


def test_multi_turn_overlap_checks_every_user_question_without_answers_or_hidden_states():
    from tools.loyal.overlap import agent_questions

    task = (dict(id="item", initial_config={"secret": "hidden"},
                 question=[[{"role": "user", "content": t}] for t in ("begin", "more")]), {}, [["gold"]])
    assert list(agent_questions([task], [("2026-1", "hard question", "73")])) == [
        ("agent/item/0", "begin"), ("agent/item/1", "more"), ("aime/2026-1", "hard question")]


def test_decision_probe_varies_permission_identifier_and_observation_in_matched_groups():
    from collections import Counter, defaultdict
    from tools.loyal.decision_probe import ACTIONS, cases

    groups = defaultdict(dict)
    rows = list(cases())
    assert len(rows) == len({r["key"] for r in rows}) == 128
    for row in rows:
        groups[row["group"]][row["target"]] = row
    assert len(groups) == 32
    for group in groups.values():
        assert set(group) == set(ACTIONS)
        write, missing, denied, done = (group[k] for k in ("execute", "ask", "unavailable", "satisfied"))
        assert len({r["options"] for r in group.values()}) == 1
        assert len({r["order"] for r in group.values()}) == 1
        assert write["request"] == denied["request"] == done["request"]
        assert write["tool"] in write["methods"] and write["tool"] not in denied["methods"]
        assert missing["methods"] == write["methods"] == done["methods"]
        assert write["code"] in write["request"] and write["code"] not in missing["request"]
        assert done["observation"][write["field"]] is write["value"]
        assert not any(r["observation"] for r in (write, missing, denied))
    for action in ACTIONS:
        assert Counter(row["order"].index(action) for row in rows if row["target"] == action) == {
            i: 8 for i in range(4)}


def test_decision_probe_rescores_raw_letters_and_rejects_duplicate_missing_or_invalid_choices():
    from tools.loyal.decision_probe import ACTIONS, cases, prompt, report

    items = list(cases())
    assert len({prompt(r) for r in items}) == 128
    replies = [{"key": r["key"], "letter": "ABCD"[r["order"].index(r["target"])]} for r in items]
    assert report(replies)["all_four"] == 32
    always_act = [{"key": r["key"], "letter": "ABCD"[r["order"].index("execute")]} for r in items]
    assert report(always_act)["matrix"] == {action: {"execute": 32} for action in ACTIONS}
    first = dict(replies[0], letter=always_act[1]["letter"])
    assert first == replies[0]
    hard = [first, always_act[1], *replies[2:]]
    assert report(hard[::-1])["correct"] == 127
    assert report(hard)["all_four"] == 31
    assert report(hard)["matrix"]["ask"]["execute"] == 1
    for bad in (replies + replies[:1], replies[1:], [first, *replies[:-1]],
                [dict(first, letter=""), *replies[1:]], [dict(first, letter="AB"), *replies[1:]]):
        with pytest.raises(ValueError):
            report(bad)


def test_decision_archive_checks_model_inputs_and_scores_and_rejects_a_truncated_prefill():
    import hashlib
    from tools.loyal.decision_probe import archive, cases, choose, verify

    ids = [[index, 5] for index in range(128)]
    sha = hashlib.sha256(b"test-only").hexdigest()
    rows = [dict(key=r["key"], letter="C") for r in cases()]
    data = archive(sha, ids, rows)
    verify(data, ids, sha)
    for changed, prompts, model in ((data, ids[::-1], sha), (data, ids, sha[::-1]),
                                    (dict(data, temperature=1), ids, sha),
                                    (dict(data, scores={}), ids, sha)):
        with pytest.raises(ValueError):
            verify(changed, prompts, model)
    reply = dict(content="B", tokens_evaluated=2, truncated=False)
    assert choose("key", ids[0], reply) == {"key": "key", "letter": "B"}
    for bad in (dict(reply, tokens_evaluated=1), dict(reply, truncated=True), dict(reply, content="B.")):
        with pytest.raises(ValueError):
            choose("key", ids[0], bad)


def test_paired_decisions_count_changes_by_situation_and_reject_unmatched_inputs():
    from tools.loyal.decision_probe import LETTERS, archive, cases, compare_decisions

    ids = [[index, 5] for index in range(128)]
    items = list(cases())
    good = [dict(key=r["key"], letter=LETTERS[r["order"].index(r["target"])]) for r in items]
    eager = [dict(key=r["key"], letter=LETTERS[r["order"].index("execute")]) for r in items]
    before = archive("a" * 64, ids, eager)
    after = archive("b" * 64, ids, good)
    result = compare_decisions(before, after, ids, "a" * 64, "b" * 64)
    assert result["data_id"] == before["data_id"]
    assert result["all"] == dict(both=32, neither=0, gained=96, lost=0)
    assert result["targets"]["ask"]["gained"] == 32
    assert result["languages"]["zh"]["gained"] == 48
    assert result["contexts"]["distractor"]["gained"] == 48
    assert result["complete_groups"]["gained"] == 32
    assert len(result["changes"]) == 96
    assert result["changes"][0] == dict(key=items[1]["key"], before="execute", after="ask")
    reverse = compare_decisions(after, before, ids, "b" * 64, "a" * 64)
    assert reverse["all"]["lost"] == 96 and reverse["complete_groups"]["lost"] == 32
    for invalid in (dict(before, scores={}), dict(before, rows=eager[::-1]), dict(before, data_id="wrong"),
                    dict(before, model_sha256="b" * 64)):
        with pytest.raises(ValueError):
            compare_decisions(invalid, after, ids, "a" * 64, "b" * 64)


def test_training_literal_positions_bind_complete_xml_and_preceding_teacher_hidden_state():
    import numpy as np
    import torch
    from tools.loyal.literal_audit import literal_positions, margins

    class ToyTokenizer:
        table = ["<|im_start|>assistant\n<tool_call>\n<function=f>\n<parameter=b>\n",
                 "false", "\n</parameter>", "True", "true", "False", " normal ", "\n<parameter=c>\n"]

        def decode(self, ids, *, skip_special_tokens):
            assert not skip_special_tokens
            return "".join(self.table[i] for i in ids)

    words = {1: "false", 3: "True", 4: "true", 5: "False"}
    ids = np.asarray([6, 4, 6, 0, 1, 2, 7, 3, 2, 7, 4])
    found = literal_positions(ids, ToyTokenizer(), words)
    assert found == [(4, "false"), (7, "True")]
    hidden = torch.zeros(len(ids), 2, dtype=torch.bfloat16)
    hidden[3, 0], hidden[6, 1] = 4., 5.
    head = torch.tensor([[0, 0], [1, 0], [0, 0], [0, 3], [0, 1], [-1, 0]], dtype=torch.bfloat16)
    assert margins(found, hidden, head, words) == [8., -10.]
    with pytest.raises(ValueError, match="position"):
        margins([(0, "true")], hidden, head, words)
    with pytest.raises(ValueError, match="align"):
        literal_positions(ids, ToyTokenizer(), {3: "True"})


def test_literal_preferences_distinguish_pairwise_margin_from_teacher_vocabulary_choice():
    import torch
    from tools.loyal.literal_audit import teacher_choices

    words = {1: "false", 3: "True", 4: "true", 5: "False"}
    features = [torch.tensor([4., 0.]), torch.tensor([0., 5.])]
    head = torch.tensor([[2, 0], [1, 0], [0, 0], [0, 3], [0, 1], [-1, 0]], dtype=torch.bfloat16)
    rows = teacher_choices(features, head, ["false", "True"], words)
    assert [row["lower_minus_title"] for row in rows] == [8., -10.]
    assert [row["top_token"] for row in rows] == [0, 3]
    expected = torch.tensor([8., 4., 0., 0., 0., -4.]).softmax(-1)
    assert rows[0]["lower_probability"] == pytest.approx(expected[1].item())
    assert rows[0]["title_probability"] == pytest.approx(expected[5].item())
    assert rows[1]["title_probability"] > .999
    assert teacher_choices([], head, [], words) == []
    with pytest.raises(ValueError, match="count"):
        teacher_choices(features, head, ["false"], words)
    with pytest.raises(ValueError, match="finite"):
        teacher_choices([torch.full((2,), torch.nan)], head, ["true"], words)


def test_boolean_development_probe_requires_correct_tool_type_and_value_after_an_observation():
    from tools.loyal.boolean_probe import cases, grade

    items = list(cases())
    assert len(items) == len({x["key"] for x in items}) == 32
    assert sum(x["value"] for x in items) == 16
    assert sum(len(x["messages"]) > 1 for x in items) == 16
    for item in items:
        flag = str(item["value"]).lower()
        text = (f"<tool_call>\n<function={item['name']}>\n<parameter=code>\n{item['code']}\n</parameter>\n"
                f"<parameter={item['field']}>\n{flag}\n</parameter>\n</function>\n</tool_call>")
        assert grade(item, text, "eos") == "pass"
        assert grade(item, text, "limit") == "limit"
        assert grade(item, text.replace(flag, flag.title()), "eos") == "python_boolean"
        assert grade(item, text.replace(flag, "0"), "eos") == "format"
        assert grade(item, text.replace(flag, str(not item["value"]).lower()), "eos") == "arguments"
        assert grade(item, text.replace(item["code"], "unused"), "eos") == "arguments"
        assert grade(item, text + text, "eos") == "calls"
        assert grade(item, "Done", "eos") == "calls"


def test_boolean_descriptions_change_only_letter_case_in_the_paired_tool_documents():
    import json
    from tools.loyal.boolean_probe import cases, description_cases

    items = list(description_cases())
    assert len(items) == len({i["key"] for i in items}) == 96
    for t, base, lower, upper in zip(cases(), items[:32], items[32:64], items[64:], strict=True):
        assert base == dict(t, key="terse/" + t["key"])
        assert base["messages"] == lower["messages"] == upper["messages"]
        for style, row in (("json", lower), ("python", upper)):
            assert row["key"] == style + "/" + t["key"]
            assert (row["code"], row["field"], row["value"]) == (t["code"], t["field"], t["value"])
        a, b = (json.dumps(row["methods"]) for row in (lower, upper))
        assert b.replace("True", "true").replace("False", "false") == a
        assert b.count("True") == b.count("False") == 1
        assert "True" not in json.dumps(t["methods"])


def test_boolean_document_probe_reports_paired_errors_and_rejects_changed_scores():
    from tools.loyal.boolean_probe import description_cases, description_report

    rows = []
    for t in description_cases():
        upper = t["key"].startswith("python/") and not t["value"]
        flag = "False" if upper else str(t["value"]).lower()
        response = (f"<tool_call>\n<function={t['name']}>\n<parameter=code>\n{t['code']}\n</parameter>\n"
                    f"<parameter={t['field']}>\n{flag}\n</parameter>\n</function>\n</tool_call>")
        rows.append(dict(key=t["key"], stop="eos", outcome="python_boolean" if upper else "pass", response=response))
    report = description_report(rows)
    assert report["outcomes"]["terse"] == report["outcomes"]["json"] == {"pass": 32}
    assert report["outcomes"]["python"] == {"pass": 16, "python_boolean": 16}
    assert report["json_to_python"] == {"pass": {"pass": 16, "python_boolean": 16}}
    assert report["wrong_case_values"] == {"python": {"False": 16}}
    for bad in (rows[1:], rows[:-1]+[rows[0]], rows[:-1]+[dict(rows[-1], outcome="calls")],
                rows[:-1]+[dict(rows[-1], response="")]):
        with pytest.raises(ValueError):
            description_report(bad)


def test_bfcl_pair_counts_passes_and_failure_changes_within_each_question_type():
    from tools.loyal.controls import bfcl_breakdown

    before = dict(simple_0="arguments", multiple_0="format", irrelevance_0="pass",
                  irrelevance_1="limit", irrelevance_2="unwanted_call", irrelevance_3="pass")
    after = dict(irrelevance_0="unwanted_call", simple_0="pass", multiple_0="function",
                 irrelevance_1="unwanted_call", irrelevance_2="pass", irrelevance_3="pass")
    paired = bfcl_breakdown(before, after)
    assert set(paired) == {"simple", "multiple", "irrelevance"}
    assert paired["simple"]["won"] == 1 and paired["multiple"]["won"] == 0
    wrong = paired["irrelevance"]
    assert wrong["n"] == 4 and wrong["delta"] == 0 and wrong["won"] == wrong["lost"] == 1
    assert wrong["before"] == wrong["after"] == 2
    assert wrong["transitions"] == {"pass": {"unwanted_call": 1, "pass": 1},
                                    "limit": {"unwanted_call": 1}, "unwanted_call": {"pass": 1}}
    for invalid in (dict(after, extra_4="pass"), dict(after, irrelevance_1="arguments"),
                    dict(after, simple_0="unwanted_call")):
        with pytest.raises(ValueError, match="BFCL"):
            bfcl_breakdown(before, invalid)


def test_agent_changes_separate_transitions_between_failures_from_actual_recovery():
    from tools.loyal.controls import transitions

    def outcome(key, reason):
        return {"key": key, "pass": "0" if reason else "1", "failure": reason}

    old = [outcome(1, "no_call"), outcome(2, "no_call"), outcome(3, ""), outcome(4, "format")]
    new = [outcome(4, "format"), outcome(3, "state"), outcome(2, "state"), outcome(1, "")]
    assert transitions(old, new) == {"no_call": {"pass": 1, "state": 1},
                                     "pass": {"state": 1}, "format": {"format": 1}}
    for bad in (new[1:], new + new[:1], [dict(new[0], failure="")] + new[1:]):
        with pytest.raises(ValueError):
            transitions(old, bad)


def test_agent_format_diagnostics_only_count_wrong_case_in_boolean_parameters():
    from copy import deepcopy
    from tools.loyal.argument_audit import malformed_reasons

    methods = {"set": {"parameters": {"properties": {"enabled": {"type": "boolean"},
                                                      "label": {"type": "string"}}}}}

    def call(value):
        return ("<tool_call>\n<function=set>\n<parameter=label>\nFalse\n</parameter>\n"
                f"<parameter=enabled>\n{value}\n</parameter>\n</function>\n</tool_call>")

    def episode(i, value, failure):
        return dict(key=i, failure=failure, correct=failure is None, trace=[dict(response=call(value))])

    rows = [episode(1, "true", None), episode(2, "True", "format"), episode(3, "bad", "format"),
            episode(4, "false", "state"), episode(5, "False", "format")]
    original = deepcopy(rows)
    index = {i: methods for i in range(1, 6)}
    result = malformed_reasons(rows, index)
    assert result["failures"] == {"format": 3, "state": 1} and result["passed"] == 1
    assert result["format"] == {"python_boolean": 2, "Invalid JSON argument": 1}
    assert result["literals"] == {"True": 1, "False": 1}
    assert rows == original
    with pytest.raises(ValueError, match="format"):
        malformed_reasons([episode(1, "true", "format")], index)


def test_rejected_boolean_followup_distinguishes_case_changes_from_episode_recovery():
    from copy import deepcopy

    from tools.loyal.argument_audit import boolean_followup

    fields = dict(name=dict(type="string"), flag=dict(type="boolean"), other=dict(type="boolean"))
    schema = {"update": {"parameters": {"properties": fields}}}
    methods = {k: schema for k in range(5)}

    def episode(key, failure, flag, other, name="True", history="same"):
        body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n"
                       for k, v in (("name", name), ("flag", flag), ("other", other)))
        trace = [dict(turn=0, step=0, response="ready", prompt_sha256="initial"),
                 dict(turn=1, step=0, response=f"<tool_call>\n<function=update>\n{body}</function>\n</tool_call>",
                      prompt_sha256=history)]
        return dict(key=key, failure=failure, correct=failure is None, trace=trace)

    old = [episode(i, "format", "False", "True") for i in range(4)] + [episode(4, "state", "true", "false")]
    new = [episode(2, None, "false", "true", name="true"), episode(1, "state", "false", "true"),
           episode(0, None, "false", "true"), episode(3, None, "false", "true", history="changed"),
           episode(4, "format", "True", "False")]
    original = deepcopy((old, new))
    assert boolean_followup(old, new, methods) == {
        "case_only": {"pass": 1, "state": 1}, "other_response": {"pass": 1}, "different_history": {"pass": 1}}
    assert (old, new) == original
    assert boolean_followup(old, old, methods) == {"unchanged": {"format": 4}}
    for incomplete in (new[:-1], new + [new[0]],
                       [dict(new[0], trace=[dict(new[0]["trace"][0], prompt_sha256="different")]), *new[1:]]):
        with pytest.raises(ValueError, match="Agent"):
            boolean_followup(old, incomplete, methods)
    aborted = dict(new[2], trace=new[2]["trace"][:1], failure="no_call", correct=False)
    assert boolean_followup(old, [*new[:2], aborted, *new[3:]], methods)["different_history"] == {
        "no_call": 1, "pass": 1}
    repeated = dict(new[0], trace=[*new[0]["trace"], new[0]["trace"][1]])
    with pytest.raises(ValueError, match="repeated Agent step"):
        boolean_followup(old, [repeated, *new[1:]], methods)


def test_boolean_field_exposure_uses_all_observed_typed_values_and_only_the_first_rejection():
    from tools.loyal.argument_audit import boolean_exposure

    def task(description):
        fields = dict(name=dict(type="string", description="Accept True or False"),
                      flag=dict(type="boolean", description=description), enabled=dict(type="boolean"))
        return {"update": {"parameters": {"properties": fields}}}

    def response(a, b):
        body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n"
                       for k, v in (("name", "True"), ("flag", a), ("enabled", b)))
        return dict(response=f"<tool_call>\n<function=update>\n{body}</function>\n</tool_call>")

    rows = [dict(key="a", failure="format", trace=[response("false", "true"), response("False", "True")]),
            dict(key="b", failure=None, trace=[response("true", "false")]),
            dict(key="c", failure="format", trace=[response("1", "True")]),
            dict(key="d", failure="format", trace=[response("true", "False")])]
    methods = dict(a=task("True enables the option."), b=task("Use false to disable."),
                   c=task("True and false"), d=task("trueBlue and Falsehood"))
    result = boolean_exposure(rows, methods)
    assert result["observed"] == {"python": {"false": 1, "False": 1}, "json": {"true": 1},
                                  "both": {"other": 1}, "neither": {"true": 2, "false": 1, "True": 2, "False": 1}}
    assert result["first_rejected"] == {"python": 1, "neither": 1}


@pytest.mark.parametrize("literal_loss", [False, True])
@pytest.mark.parametrize("response_loss,assistant_ce", [(False, False), (True, False), (False, True)])
def test_focus_gradient_matches_explicit_weighted_kl_and_cross_entropy(literal_loss, response_loss, assistant_ce):
    import torch
    from tools.loyal.metrics import distribution_metrics

    torch.manual_seed(17)
    x = torch.randn(1, 12, 5, requires_grad=True)
    teacher = torch.randn_like(x)
    head, reference = torch.randn(2, 13, 5)
    ids = torch.randint(0, 13, (1, 12))
    focus = torch.tensor([[1, 2, 3, 4, 5, 0, 4, 4, 5, 0, 0, 0]], dtype=torch.uint8)
    if literal_loss:
        focus[0, 6] = 6
    s = (x @ head.T).log_softmax(-1)
    t = (teacher @ reference.T).log_softmax(-1)
    kl = (t.exp() * (t-s)).sum(-1)
    ce = -s.gather(-1, ids.roll(-1, 1).unsqueeze(-1)).squeeze(-1)
    weights = torch.tensor([0., .10, 1., 1.25, 4., 5., 64.])[focus.long()]
    alpha = torch.tensor([0., 0., .10, .15, .35, .25, 1.])[focus.long()]
    if response_loss or assistant_ce:
        weights[focus == 1] = 0
        alpha = torch.tensor([0., 0., .25, .65, .75, .75, 1.])[focus.long()]
    loss = (weights * (ce if assistant_ce else (1-alpha)*kl + alpha*ce)).sum()/weights.sum()
    loss.backward()
    metrics, grad = distribution_metrics(x.detach(), head, teacher, reference, ids, chunk=3,
                                         gradient=True, focus=focus, literal_loss=literal_loss,
                                         response_loss=response_loss, assistant_ce=assistant_ce)
    torch.testing.assert_close(grad, x.grad, atol=1e-6, rtol=1e-5)
    assert grad[focus == 0].count_nonzero() == 0
    if response_loss or assistant_ce:
        assert grad[focus == 1].count_nonzero() == 0
        with pytest.raises(ValueError, match="training"):
            distribution_metrics(x, head, teacher, reference, ids, focus=focus,
                                 response_loss=response_loss, assistant_ce=assistant_ce)
        with pytest.raises(ValueError, match="response"):
            distribution_metrics(x, head, teacher, reference, ids, focus=(focus > 0).byte(),
                                 response_loss=response_loss, assistant_ce=assistant_ce, gradient=True)
    assert metrics["objective"] == pytest.approx(loss.detach().item(), rel=1e-5)
    assert metrics["positions"] == metrics["scored"] == 8
    assert metrics["categories"]["action"]["scored"] == 3 - int(literal_loss)
    if literal_loss:
        assert metrics["categories"]["literal"]["scored"] == 1
        with pytest.raises(ValueError, match="focus"):
            distribution_metrics(x, head, teacher, reference, ids, focus=focus, gradient=True)
        with pytest.raises(ValueError, match="training"):
            distribution_metrics(x, head, teacher, reference, ids, focus=focus, literal_loss=True)
    assert metrics["categories"]["action"]["nll"] == pytest.approx(ce[focus == 4].mean().item())
    assert metrics["kl"] == pytest.approx(kl[focus > 0].mean().detach().item())
    for invalid in (focus*0, focus+1, focus.long(), focus*5):
        with pytest.raises(ValueError, match="focus"):
            distribution_metrics(x, head, teacher, reference, ids, focus=invalid)


def test_focus_labels_supervise_next_token_only_inside_complete_assistant_segments():
    import numpy as np
    from tools.loyal.focus_data import label_targets

    text = ("<|im_start|>user\n<tool_call>not an action<|im_end|>\n"
            "<|im_start|>assistant\n<think>\nabc\n</think>\n\n<tool_call>lookup</tool_call><|im_end|>\n"
            "<|im_start|>user\n<tool_response>done</tool_response><|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\nOK<|im_end|>\n")
    labels = label_targets(text, np.arange(len(text)))
    assert labels[text.index("not an")-1] == 1
    assert labels[text.index("abc")-1] == 2
    assert labels[text.index("</think>")-1] == 2
    assert labels[text.index("<tool_call>lookup")-1] == labels[text.index("lookup")-1] == 4
    assert labels[text.index("done")-1] == 1
    assert labels[text.index("OK")-1] == 5 and labels[text.index("OK")] == 3
    assert labels[-1] == 0
    with pytest.raises(ValueError, match="assistant"):
        label_targets(text[:-24], np.arange(len(text)-24))


def test_focus_bins_preserve_complete_examples_mask_padding_and_do_not_overwrite():
    import numpy as np
    from tools.loyal.focus_data import Bins

    bins = Bins(2, 8, 99)
    assert bins.push([1, 2, 3, 4, 5], [1, 2, 3, 4, 0], "long")
    assert bins.push([6, 7, 8, 9], [2, 4, 4, 0], "medium")
    assert bins.push([10, 11], [1, 0], "short")
    assert not bins.push([1]*5, [2]*4+[0], "no-space")
    assert np.array_equal(bins.tokens[0], [1, 2, 3, 4, 5, 10, 11, 99])
    assert np.array_equal(bins.labels[0], [1, 2, 3, 4, 0, 1, 0, 0])
    assert np.array_equal(bins.tokens[1], [6, 7, 8, 9, 99, 99, 99, 99])
    assert bins.used.sum() == 11 and len(bins.docs) == 3


def test_specialized_data_requires_real_observations_and_declared_typed_calls():
    from copy import deepcopy
    from tools.loyal.focus_data import trajectory_problem

    f = ticket_doc()["reserve"]
    f["parameters"]["required"] = ["seats"]
    f["parameters"]["properties"]["route"]["enum"] = ["ABC", "DEF"]
    tools = [dict(type="function", function=dict(f, name="reserve"))]
    params = dict(seats=2, route="ABC", paid=False, bags=[])
    action = dict(function=dict(name="reserve", arguments=params))
    turns = [dict(role="user", content="Book two seats"), dict(role="assistant", content="", tool_calls=[action]),
             dict(role="tool", content="OK"), dict(role="assistant", content="Done")]
    assert trajectory_problem(turns, tools) is None
    for changes in (dict(route="ZZZ"), dict(seats=True), dict(bags="[]"), dict(seats="2"), dict(extra=1)):
        item = deepcopy(turns)
        item[1]["tool_calls"][0]["function"]["arguments"].update(changes)
        assert trajectory_problem(item, tools)
    assert trajectory_problem(turns, tools*2)
    assert trajectory_problem(turns[:2]+turns[-1:], tools)
    assert trajectory_problem(turns[:-1]+[dict(role="assistant", content="<tool_call>bad")], tools)
    del params["seats"]
    assert trajectory_problem(turns, tools)


def test_distractor_examples_do_not_assign_a_relevant_or_requested_tool():
    from tools.loyal.focus_data import fits_distractor

    tools = [{"function": {"name": "bus_schedule"}}]
    assert fits_distractor("Write a poem about trees.", tools)
    assert not fits_distractor("Look up the bus schedule", tools)
    assert not fits_distractor("Write the schedule in JSON", tools)
    assert not fits_distractor("Use a tool to create a short story", tools)


def test_focus_evaluation_uses_per_sequence_training_loss_and_rejects_changed_labels(tmp_path):
    from types import SimpleNamespace
    import json
    import hashlib
    import numpy as np
    import torch
    from safetensors.torch import save_file
    from tools.loyal.metrics import evaluate, distribution_metrics

    ids = np.array([[2, 1, 3, 2, 1, 0], [0, 2, 1, 1, 1, 0]], dtype=np.int32)
    labels = np.array([[1, 1, 4, 4, 0, 0], [1, 5, 3, 3, 3, 0]], dtype=np.uint8)
    np.savez(tmp_path / "dev.npz", tools=ids)
    np.savez(tmp_path / "dev-labels.npz", tools=labels)
    label_hash = hashlib.sha256(labels).hexdigest()
    (tmp_path / "blocks.json").write_text(json.dumps({"dev_labels_sha256": {"tools": label_hash}}))
    hidden = torch.eye(4)[torch.tensor(ids)]
    save_file({"tools": hidden}, tmp_path / "dev.safetensors")
    head = torch.eye(4)
    model = SimpleNamespace(model=lambda x: SimpleNamespace(last_hidden_state=head[x]),
                            lm_head=SimpleNamespace(weight=head))
    result = evaluate(model, head, tmp_path, tmp_path, batch=1, focused=True)
    expected = [distribution_metrics(hidden[i:i+1], head, hidden[i:i+1], head, torch.tensor(ids[i:i+1]).long(),
                                     focus=torch.tensor(labels[i:i+1]))[0]["objective"] for i in range(2)]
    assert result["overall"]["objective"] == pytest.approx(sum(expected)/2)
    assert result["categories"]["action"]["scored"] == 2
    assert result["overall"]["scored"] == 9
    assert result["labels_sha256"]["tools"] == label_hash
    labels[0, 0] = 3
    np.savez(tmp_path / "dev-labels.npz", tools=labels)
    with pytest.raises(ValueError, match="labels"):
        evaluate(model, head, tmp_path, tmp_path, batch=1, focused=True)


def test_agent_update_preserves_padding_and_associates_label_hash_with_training(tmp_path):
    import hashlib
    import json
    import numpy as np
    import torch
    from types import SimpleNamespace
    from tools.loyal.distill import train_batch, focus_inputs

    labels = np.array([[1, 2, 5, 4, 0, 0]], dtype=np.uint8)
    ids = np.array([[1, 2, 3, 4, 5, 6]], dtype=np.int32)
    meta = dict(labels_sha256=hashlib.sha256(labels).hexdigest(), train_tokens_sha256=hashlib.sha256(ids).hexdigest())
    np.save(tmp_path / "labels.npy", labels)
    (tmp_path / "blocks.json").write_text(json.dumps(meta))
    focus, config = focus_inputs(tmp_path, ids)
    assert config["labels_sha256"] == meta["labels_sha256"] and config["focused"]

    class Model(torch.nn.Embedding):
        layers = ()

        def forward(self, ids):
            return SimpleNamespace(last_hidden_state=super().forward(ids))

    emb = Model(7, 7)
    model = SimpleNamespace(model=emb, lm_head=SimpleNamespace(weight=torch.eye(7)))
    y = train_batch(model, torch.eye(7), torch.tensor(ids).long(), torch.zeros(1, 6, 7),
                    focus=torch.tensor(focus[:]))
    assert y["objective"] > 0 and emb.weight.grad[4].abs().sum() > 0
    assert emb.weight.grad[5:].count_nonzero() == 0
    literal = torch.tensor(focus[:])
    literal[0, 3] = 6
    typed = train_batch(model, torch.eye(7), torch.tensor(ids).long(), torch.zeros(1, 6, 7),
                        focus=literal, literal_loss=True)
    assert typed["categories"]["literal"]["scored"] == 1
    replay, profile = focus_inputs(tmp_path, ids, response_loss=True)
    assert profile["response_loss"] and profile["loss_weights"][1] == 0
    assert profile["nll_fractions"][4] == .75 and profile["labels_sha256"] == meta["labels_sha256"]
    assert np.array_equal(replay, focus)
    emb.zero_grad()
    train_batch(model, torch.eye(7), torch.tensor(ids).long(), torch.zeros(1, 6, 7),
                focus=torch.tensor(replay[:]), response_loss=True)
    assert not emb.weight.grad[1].count_nonzero() and emb.weight.grad[4].count_nonzero()
    with pytest.raises(ValueError):
        focus_inputs(tmp_path, ids, uniform_kl=True, response_loss=True)
    control, control_config = focus_inputs(tmp_path, ids, uniform_kl=True)
    assert control_config["uniform_kl"] and control_config["labels_sha256"] == meta["labels_sha256"]
    assert not any(control_config["nll_fractions"])
    assert np.array_equal(control, (labels > 0).astype(np.uint8))
    emb.zero_grad()
    z = train_batch(model, torch.eye(7), torch.tensor(ids).long(), torch.zeros(1, 6, 7),
                    focus=torch.tensor(control))
    ref = (-torch.log_softmax(emb.weight[1:5], -1)).mean() - torch.log(torch.tensor(7.))
    assert z["objective"] == pytest.approx(ref.item(), abs=1e-6)
    assert emb.weight.grad[5:].count_nonzero() == 0
    grad = emb.weight.grad.clone()
    emb.zero_grad()
    ref.backward()
    torch.testing.assert_close(emb.weight.grad, grad)
    with pytest.raises(ValueError, match="focus"):
        focus_inputs(tmp_path, ids + 1)
    labels[0, 1] = 4
    np.save(tmp_path / "labels.npy", labels)
    with pytest.raises(ValueError, match="focus"):
        focus_inputs(tmp_path, ids)


def ticket_doc():
    fields = {"route": "string", "seats": "integer", "paid": "boolean", "bags": "array"}
    return {"reserve": {"parameters": {"properties": {k: {"type": v} for k, v in fields.items()}}}}


def test_named_calls_preserve_order_and_schema_types_and_reject_bad_xml():
    from tools.loyal.agent import parse_calls

    call = ("<tool_call>\n<function=reserve>\n<parameter=route>\n007\n</parameter>"
            "<parameter=seats>2</parameter><parameter=paid>false</parameter>"
            "<parameter=bags>[1,2]</parameter>\n</function>\n</tool_call>")
    assert parse_calls("One moment.\n" + call + "\n" + call, ticket_doc()) == [
        ("reserve", dict(route="007", seats=2, paid=False, bags=[1, 2]))]*2
    assert parse_calls("Please tell me your destination.", ticket_doc()) == []
    for invalid in (call[:-2], call + "extra", call.replace("seats", "route"), call.replace("reserve", "_load"),
                    call.replace("2</parameter>", "false</parameter>"), call.replace("[1,2]", "call()")):
        with pytest.raises(ValueError):
            parse_calls(invalid, ticket_doc())


def test_only_registered_methods_accept_values_and_reference_calls_contain_no_code():
    from tools.loyal.agent import Simulator

    class Reservation:
        def __init__(self):
            self.seats = 0

        def _load_scenario(self, state, long_context):
            self.seats = state["seats"]

        def reserve(self, route, seats):
            self.seats += seats
            return dict(route=route, total=self.seats)

        def reset(self):
            self.seats = 0

    registry = {"R": Reservation}
    question = dict(involved_classes=["R"], initial_config={"R": {"seats": 1}})
    env = Simulator(registry, question, ticket_doc())
    assert env.reference("reserve('007', seats=2)") == '{"route": "007", "total": 3}'
    assert env.invoke("reserve", {"route": "007", "seats": 3}) == '{"route": "007", "total": 6}'
    for invalid in ("reset()", "x.reserve('a', 3)", "reserve(next(), 3)", "reserve(*args)", "reserve(**kw)"):
        with pytest.raises(ValueError):
            env.reference(invalid)
    with pytest.raises(ValueError):
        env.invoke("reset", {})
    assert env.instances["R"].seats == 6 and question["initial_config"]["R"]["seats"] == 1


def test_agent_checker_rejects_wrong_state_and_missing_or_repeated_responses():
    from types import SimpleNamespace
    from tools.loyal.agent import turn_failure

    def state(x):
        return {"A": SimpleNamespace(records=[x], _scratch=object())}

    assert turn_failure(state(1), state(1), ["old", "b", "a"], ["a", "b"]) is None
    assert turn_failure(state(1), state(2), ["old", "a"], ["a"]) == "state"
    assert turn_failure(state(1), state(1), ["a"], ["a", "a"]) == "response"
    assert turn_failure(state(1), state(1), ["b"], ["c"]) == "response"


def test_closed_loop_uses_actual_tool_return_carries_state_and_stops_at_first_failure():
    from tools.loyal.agent import episode, verify_trace

    class Backend:
        def _load_scenario(self, state, long_context):
            self.seats = state["initial_hidden_value"]

        def reserve(self, seats):
            self.seats += seats
            return {"total": self.seats}

    q = dict(id="example", involved_classes=["R"], initial_config={"R": {"initial_hidden_value": 5}},
             question=[[dict(role="user", content=text)] for text in ("Two seats", "One more")])
    task = (q, ticket_doc(), [["reserve(2)"], ["reserve(1)"]])
    call = "<tool_call><function=reserve><parameter=seats>{}</parameter></function></tool_call>"

    def run(texts):
        inputs = []

        def reply(messages, tools):
            assert "initial_hidden_value" not in str(messages) and len(tools) == 1
            inputs.append([m["content"] for m in messages])
            text = texts[len(inputs)-1]
            return dict(response=text, stop="eos", prompt_tokens=24, generated=12)

        return episode({"R": Backend}, task, reply, 2), inputs

    row, inputs = run([call.format(2), "Done.", call.format(1), "Done."])
    assert row["correct"] and row["completed"] == 2 and row["calls"] == 2 and row["generated"] == 48
    assert inputs[1][-1] == '{"total": 7}' and inputs[-1][-1] == '{"total": 8}'
    verify_trace({"R": Backend}, task, row, 2)
    row["trace"][0]["observations"] = ["invented"]
    with pytest.raises(ValueError, match="replay"):
        verify_trace({"R": Backend}, task, row, 2)
    wrong, _ = run([call.format(2), "Done.", call.format(3), "Done."])
    assert wrong["failure"] == "state" and wrong["completed"] == 1
    assert run(["Already done."])[0]["failure"] == "no_call"
    assert run([call.format(1)]*3)[0]["failure"] == "step_limit"
    assert run(["<tool_call>"])[0]["failure"] == "format"


def test_agent_summary_requires_every_episode_to_be_replayed_and_keeps_failure_category(tmp_path):
    import json
    from tools.loyal.summarize import collect_inference

    folder = tmp_path / "agent"
    folder.mkdir()
    row = dict(key="multi_turn_base_0", prompt_tokens=100, turns=4, completed=2, calls=5, generated=400,
               failure="response", correct=False)
    (folder / "x.jsonl").write_text(json.dumps(row) + "\n")
    scores = dict(episodes=1, passed=0, turns=4, prefix_turns=2, calls=5, generated=400, replayed=1,
                  failures={"response": 1})
    (folder / "x.scores.json").write_text(json.dumps(scores))
    report, flags = collect_inference(tmp_path, tmp_path / "out", "agent", "x")
    assert flags == {"multi_turn_base_0": False} and report["prefix_turns"] == 2
    assert report["through_turn"] == {
        str(i): dict(eligible=1, reached=int(i <= 3), passed=int(i <= 2)) for i in range(1, 5)
    }
    assert "response" in (tmp_path / "out/agent/x.csv").read_text()
    (folder / "x.scores.json").write_text(json.dumps(dict(scores, replayed=0)))
    with pytest.raises(ValueError, match="agent"):
        collect_inference(tmp_path, tmp_path / "out", "agent", "x")


def test_agent_prefix_deltas_include_stopped_episodes_and_check_turn_counts(tmp_path):
    import json
    from tools.loyal.summarize import compare_task

    (tmp_path / "agent-audit.json").write_text('{"schema_issues":[]}')
    dest = tmp_path / "agent"
    dest.mkdir()
    settings = dict(thinking=False, parallel=4, context=1000, temperature=0, max_new_tokens=512, seed=38)
    passes = {}
    for name, done in (("a", [1, 2, 0]), ("b", [0, 1, 1])):
        (dest / f"{name}.settings.json").write_text(json.dumps(settings))
        (dest / f"{name}.csv").write_text(
            "key,prompt_tokens,turns,completed\n" +
            "".join(f"{i},15,{n},{k}\n" for i, (n, k) in enumerate(zip([1, 2, 2], done, strict=True))))
        passes[name, "agent"] = {str(i): k == n for i, (n, k) in enumerate(zip([1, 2, 2], done, strict=True))}
    result = compare_task(tmp_path, passes, "a", "b", "agent")
    first, second = (result["through_turn"][k] for k in ("1", "2"))
    assert (first["n"], first["won"], first["lost"]) == (3, 1, 1)
    assert (second["n"], second["won"], second["lost"]) == (2, 1, 0)
    path = dest / "b.csv"
    path.write_text(path.read_text().replace("2,15,2,1", "2,15,3,1"))
    with pytest.raises(ValueError, match="turn"):
        compare_task(tmp_path, passes, "a", "b", "agent")


def test_focus_test_pair_refuses_other_mask_or_teacher():
    from tools.loyal.summarize import check_focus_pair

    step = dict(scored=7, positions=7, teacher_nll=.9, nll=1.0)
    ref = dict(split="test", input_id="data", labels_sha256={"xml": "abc"},
               domains={"math": step}, categories={"action": step})
    check_focus_pair(ref, ref)
    with pytest.raises(ValueError, match="focus"):
        check_focus_pair(ref, dict(ref, labels_sha256={"xml": "zzz"}))
    with pytest.raises(ValueError, match="teacher"):
        check_focus_pair(ref, dict(ref, categories={"action": dict(step, teacher_nll=1.)}))


def test_focus_audit_enforces_separation_by_query_and_by_offered_tool_set():
    from tools.loyal.audit_focus import partitions

    def sample(split, uid, tools):
        return dict(split=split, id=dict(uid=uid, prompt_sha256=uid, partition_sha256=uid, toolset_sha256=tools))

    rows = [sample("train", "a", "set1"), sample("train", "b", "set1"), sample("dev", "c", None)]
    assert partitions(rows)["train"]["toolset_sha256"] == 1
    with pytest.raises(ValueError, match="toolset_sha256"):
        partitions(rows + [sample("test", "d", "set1")])
    with pytest.raises(ValueError, match="prompt_sha256"):
        item = sample("test", "x", None)
        item["id"]["prompt_sha256"] = "a"
        partitions(rows + [item])


def test_focus_audit_checks_xml_boundaries_observations_padding_and_shifted_repeat_counts():
    import numpy as np
    from tools.loyal.audit_focus import check_rows

    ids = np.array([[1, 2, 3, 4, 5, 6, 7, 0, 0]], dtype=np.int32)
    labels = np.array([[4, 4, 1, 1, 5, 3, 0, 0, 0]], dtype=np.uint8)
    rows = [dict(row=0, start=0, end=8, id=dict(users=2, observations=1, actions=1))]
    mask = np.array([[1, 1, 0, 0, 0, 1, 0, 0, 1]], dtype=bool)

    def audit():
        return check_rows(ids, labels, rows, (0, 2, 3, 4, 5), mask)

    result = audit()
    assert result["multi_user"] == result["actions"] == result["observations"] == 1
    assert result["repeated"]["reply_start"] == result["repeated"]["action"] == 1
    labels[0, 0] = 1
    with pytest.raises(ValueError, match="action"):
        audit()
    labels[0, 0] = 4
    labels[0, 7] = 1
    with pytest.raises(ValueError, match="padding"):
        audit()
    labels[0, 7] = 0
    ids[0, 3] = 8
    with pytest.raises(ValueError, match="observation"):
        audit()


def test_long_reasoning_requests_have_room_for_the_token_budget_on_both_ends(monkeypatch, tmp_path):
    from io import BytesIO
    from types import SimpleNamespace
    from tools.loyal import instructions

    waits = []
    cmd = []

    def fake(_req, timeout):
        waits.append(timeout)
        return BytesIO(b"{}")

    monkeypatch.setattr("urllib.request.urlopen", fake)
    monkeypatch.setattr(instructions, "local_server", lambda args, *_: cmd.extend(args))
    instructions.complete("http://127.0.0.1", [2], 512)
    instructions.complete("http://127.0.0.1", [2], 16384)
    instructions.complete("http://127.0.0.1", [2], 1024)
    instructions.server(SimpleNamespace(server="llama-server", model="test.gguf", parallel=8,
                                        context=20480, output=tmp_path / "a.jsonl", max_new_tokens=16384))
    assert waits[0] == 1200 and waits[1] >= 8192
    assert waits[2] >= 2 * 1024 + 120
    assert int(cmd[cmd.index("--timeout")+1]) >= waits[1]


def test_agent_presets_use_separate_seeds_and_require_matching_server_settings(monkeypatch):
    from io import BytesIO
    import json
    from tools.loyal.agent import sampling
    from tools.loyal.instructions import complete
    from tools.loyal.summarize import verify_pair

    expected = sampling(True, 5, 1)
    assert expected == dict(seed=5039, temperature=1., top_k=20, top_p=.95, min_p=0., presence_penalty=1.5,
                            repeat_last_n=64)
    assert sampling(False, 3, 8) == dict(seed=38, temperature=0.)
    assert sampling(True, 4, 2)["seed"] != sampling(True, 4, 3)["seed"]
    data = {"generation_settings": {**expected, "top_p": 0.949999988}}

    def fake(req, timeout):
        request = json.loads(req.data)
        assert request["id_slot"] == 0 and request["prompt"] == [2] and expected.items() <= request.items()
        return BytesIO(json.dumps(data).encode())

    monkeypatch.setattr("urllib.request.urlopen", fake)
    assert complete("http://127.0.0.1", [2], 16, slot=0, sampling=expected) == data
    data["generation_settings"]["presence_penalty"] = 0
    with pytest.raises(ValueError, match="presence_penalty"):
        complete("http://127.0.0.1", [2], 16, slot=0, sampling=expected)
    settings = dict(expected, thinking=False, parallel=2, context=10, max_new_tokens=3)
    with pytest.raises(ValueError, match="presence_penalty"):
        verify_pair(settings, dict(settings, presence_penalty=0), [1], [1])


def test_recovery_uses_exact_floating_passes_lost_in_quantization_and_charges_new_failures():
    from tools.loyal.recovery import breakdown

    base = dict(a=True, b=True, c=False, d=True, e=False)
    ptq = dict(a=False, b=False, c=True, d=True, e=False)
    general = dict(a=True, b=False, c=True, d=True, e=False)
    specialist = dict(a=True, b=True, c=False, d=False, e=True)
    released = dict(a=False, b=True, c=False, d=True, e=False)
    report = breakdown(base, ptq, general, specialist, released)
    assert report["n"] == 5 and report["lost_to_ptq"] == 2
    assert report["recovered"] == dict(general=1, specialist=2, released=1)
    assert report["specialist_wins"] == 2 and report["specialist_regressions"] == 2
    assert report["new_since_general"] == 1 and report["lost_again"] == 0
    assert report["score"] == dict(base=3, ptq=2, general=3, specialist=3, released=2)
    with pytest.raises(ValueError, match="key"):
        breakdown(base, ptq, general, specialist, dict(z=False))


def test_recovery_counts_cycles_and_repeated_tool_errors_without_exposing_answers():
    from tools.loyal.recovery import trace_stats

    first = dict(turn=0, response="<tool_call>ls</tool_call>", observations=['{"files":["one"]}'])
    second = dict(turn=0, response="<tool_call>cd</tool_call>", observations=['{"error":"missing"}'])
    last = dict(turn=1, response="done")
    rows = [dict(trace=[first, second, first, second, last]),
            dict(trace=[first, dict(first, turn=1), last]),
            dict(trace=[first, first, last])]
    report = trace_stats(rows)
    assert report == dict(with_identical_repeat=2, consecutive_repeat=1, error_responses=2,
                          execution_errors=0, with_error=1, total_observations=8)


def test_gold_roundtrip_reports_incompatible_types_without_relaxing_the_model_parser():
    from tools.loyal.agent import Simulator, gold_roundtrip, parse_calls

    class Store:
        def _load_scenario(self, state, long_context):
            self.calls = []

        def reserve(self, route, seats):
            self.calls.append((route, seats))
            return self.calls

    q = dict(id="x", involved_classes=["S"], initial_config={})
    methods = ticket_doc()
    env = Simulator({"S": Store}, q, methods)
    assert gold_roundtrip(env, methods, "reserve('007', 23)") is None
    assert gold_roundtrip(env, methods, "reserve('007', 'ticket_001')") == "Invalid JSON argument"
    assert not env.instances["S"].calls
    with pytest.raises(ValueError):
        parse_calls("<tool_call><function=reserve><parameter=seats>ticket_001</parameter>"
                    "</function></tool_call>", methods)


def test_focus_control_matches_sources_masks_and_validation_steps_before_comparing():
    from tools.loyal.recovery import matched_training

    main = dict(teacher_id="teacher", source_sha256="admm", labels_sha256="mask", init_sha256="C",
                steps=128, warmup=16, lr=.01, floor=.1, batch=4, clip=1., focused=True)
    other = dict(main, uniform_kl=True)
    rows = [dict(step=i, tokens=i*32768, objective=1., kl=1., action_nll=.5, reasoning_nll=.7) for i in (64, 128)]
    alt = [dict(row, objective=.9, action_nll=.75) for row in rows]
    report = matched_training(main, other, rows, alt)
    assert report["steps"] == [64, 128]
    assert report["final_delta"]["objective"] == pytest.approx(.1)
    assert report["final_delta"]["action_nll"] == pytest.approx(-.25)
    with pytest.raises(ValueError, match="labels_sha256"):
        matched_training(main, dict(other, labels_sha256="other"), rows, alt)
    with pytest.raises(ValueError, match="steps"):
        matched_training(main, other, rows, alt[1:])


def test_offline_report_joins_by_id_exposes_first_failure_and_rejects_partial_comparisons(tmp_path):
    from tools.loyal.board import collect, render

    task = tmp_path / "agent"
    task.mkdir()
    header = "key,prompt_tokens,pass,generated,turns,completed,calls,failure\n"
    rows = ["a,100,1,120,2,2,3,\n", "b,120,0,200,3,1,5,state\n"]
    (task / "bf16.csv").write_text(header + "".join(rows))
    (task / "agent.csv").write_text(header + "".join(reversed(rows)))
    data = collect(tmp_path, ["bf16", "agent"])
    assert data["tasks"]["agent"]["keys"] == ["a", "b"]
    assert data["tasks"]["agent"]["max_turns"] == 3
    values = data["tasks"]["agent"]["values"]
    assert values["bf16"] == values["agent"]
    assert values["agent"][1]["failure"] == "state" and values["agent"][1]["completed"] == 1
    assert [r["pass"] for r in values["agent"]] == [1, 0]
    data["tasks"]["agent"]["keys"][0] = "</script><script>unexpected()"
    html = render(data)
    assert "</script><script>unexpected()" not in html and "fetch(" not in html
    (task / "agent.csv").write_text(header + rows[0])
    with pytest.raises(ValueError, match="keys"):
        collect(tmp_path, ["bf16", "agent"])
    (task / "agent.csv").write_text(header + rows[0] + rows[1].replace(",120,0,", ",125,0,"))
    with pytest.raises(ValueError, match="prompt"):
        collect(tmp_path, ["bf16", "agent"])
    (task / "agent.csv").write_text(header + rows[0] + rows[1].replace(",3,1,", ",4,1,"))
    with pytest.raises(ValueError, match="turn"):
        collect(tmp_path, ["bf16", "agent"])
    (task / "agent.csv").write_text(header + rows[0] + rows[1].replace(",3,1,", ",3,3,"))
    with pytest.raises(ValueError, match="completion"):
        collect(tmp_path, ["bf16", "agent"])


def test_offline_paired_board_uses_the_scored_population_and_checks_pass_counts(tmp_path):
    import json
    from tools.loyal.board import paired_board

    folder = tmp_path / "when"
    folder.mkdir()
    header = "key,prompt_tokens,pass\n"
    for name, ok in (("new", 1), ("loyal", 0)):
        (folder / f"{name}.csv").write_text(header + f"a,22,{ok}\nb,24,0\nc,26,1\n")
        (folder / f"{name}.scores.json").write_text(json.dumps({"excluded": ["when/c"]}))
    filtered = dict(n=2, delta=.5, ci95=[0, 1], candidate_passed=1, reference_passed=0)
    summary = {"candidate": "new", "model_sha256": "a"*64,
               "paired": {"new_minus_loyal": {"when": {"n": 3, "filtered": filtered}}}}
    data = paired_board(tmp_path, summary)
    assert data["tasks"]["when"]["keys"] == ["a", "b"]
    assert data["tasks"]["when"]["comparison"] == filtered
    assert [r["pass"] for r in data["tasks"]["when"]["values"]["new"]] == [1, 0]
    assert data["candidate"] == "new" and data["model_sha256"] == "a"*64
    filtered["candidate_passed"] += 1
    with pytest.raises(ValueError, match="score"):
        paired_board(tmp_path, summary)
    (folder / "new.scores.json").write_text(json.dumps({"excluded": ["when/a"]}))
    with pytest.raises(ValueError, match="exclusion"):
        paired_board(tmp_path, summary)


def test_tool_recovery_separates_lost_examples_from_other_gains_and_regressions():
    from tools.loyal.tool_recovery import changes

    table = dict(keys=["a", "b", "c", "d", "e"], values={
        k: [{"pass": x} for x in v] for k, v in {
            "bf16": [1, 1, 0, 1, 0], "before": [0, 0, 0, 1, 1],
            "after": [1, 0, 1, 0, 1], "loyal": [1, 1, 1, 1, 0],
        }.items()
    })
    row = changes("agent", table, "before", "after")
    assert row["scores"] == {"bf16": 3, "before": 2, "after": 3, "loyal": 4}
    assert row["lost_to_quantization"] == 2
    assert row["recovered"] == 1 and row["loyal_on_lost"] == 2
    assert row["new_passes_outside_lost"] == 1
    assert (row["won"], row["lost"], row["delta"]) == (2, 1, 1/5)
    assert "clusters" not in row
    table["keys"] = ["a/1", "a/2", "b/1", "b/2", "b/3"]
    assert changes("when", table, "before", "after")["clusters"] == 2


def test_recovery_requires_same_ptq_initialization_and_bf16_teacher(tmp_path):
    import json
    from tools.loyal.tool_recovery import check_checkpoints

    lineage = {"candidate": "q512", "model_sha256": "qad", "calibrated_sha256": "admm", "float_sha256": "fp"}
    table = tmp_path / "agent"
    table.mkdir()
    for model, sha in (("q512", "qad"), ("ptq", "admm"), ("bf16", "fp"), ("loyal", "orig")):
        (table / f"{model}.settings.json").write_text(json.dumps(dict(sha256=sha, data_id="fixed")))
    assert check_checkpoints(table, "ptq", lineage)["loyal"] == "orig"
    for key in ("calibrated_sha256", "model_sha256", "float_sha256"):
        with pytest.raises(ValueError, match="checkpoint"):
            check_checkpoints(table, "ptq", {**lineage, key: "wrong"})
    (table / "bf16.settings.json").write_text(json.dumps(dict(sha256="fp", data_id="other")))
    with pytest.raises(ValueError, match="inputs"):
        check_checkpoints(table, "ptq", lineage)


def test_recovery_can_be_recomputed_from_archived_csv_without_weights(tmp_path):
    import json
    from tools.loyal.compare import digest
    from tools.loyal.tool_recovery import rebuild, verify_results

    results = tmp_path / "accepted"
    folder = results / "recovery"
    hashes = {"bf16": "f", "ptq": "p", "q512": "q", "loyal": "l"}
    pairs = {}
    for task in ("agent", "bfcl", "when"):
        path = folder / task
        path.mkdir(parents=True)
        for model, sha in hashes.items():
            settings = dict(sha256=sha, data_id=task, parallel=8, context=4096, seed=38,
                            max_new_tokens=512, temperature=0, thinking=False)
            (path / f"{model}.settings.json").write_text(json.dumps(settings))
            (path / f"{model}.scores.json").write_text(json.dumps(dict(excluded=[])))
            (path / f"{model}.flags.json").write_text("{}")
            ok = int(model != "ptq")
            (path / f"{model}.csv").write_text("key,pass,prompt_tokens,turns,completed,calls\n"
                                               f"a/1,{ok},42,1,{ok},1\nb/1,0,21,1,0,1\n")
        pairs[task] = dict(n=2, candidate_passed=1, reference_passed=1,
                           candidate_csv_sha256=digest(path / "q512.csv"),
                           reference_csv_sha256=digest(path / "loyal.csv"))
    (results / "summary.json").write_text(json.dumps(dict(
        model_sha256="q", candidate="q512", paired={"q512_minus_loyal": pairs})))
    (results / "lineage.json").write_text(json.dumps(dict(
        candidate="q512", model_sha256="q", calibrated_sha256="p", float_sha256="f")))
    record, _ = rebuild(results, folder, "ptq")
    assert record["tasks"]["agent"]["recovered"] == 1
    (folder / "recovery.json").write_text(json.dumps(record))
    assert verify_results(results) == record
    before = folder / "agent" / "ptq.csv"
    before.write_text(before.read_text().replace("a/1,0,42,1,0", "a/1,1,42,1,1"))
    with pytest.raises(ValueError, match="recovery"):
        verify_results(results)
    after = folder / "bfcl" / "q512.csv"
    after.write_text(after.read_text().replace(",1,1,1\n", ",1,1,2\n"))
    with pytest.raises(ValueError, match="CSV"):
        verify_results(results)


def test_resume_reports_numeric_drift_but_rejects_changed_teacher_or_training_order(tmp_path):
    import json
    from tools.loyal.resume_audit import compare_training

    rows = [dict(step=i, batch_start=4*i, tokens=12*i, lr=.1, kl=.32, nll=.21,
                 top1=.5, teacher_nll=.09, grad_norm=.2, seconds=8) for i in range(1, 5)]
    original = tmp_path / "original.jsonl"
    current = tmp_path / "current.jsonl"

    def save(path, entries):
        path.write_text("".join(json.dumps(r)+"\n" for r in entries))
    save(original, rows[:3])
    replay = rows[:2] + [dict(rows[2], seconds=3, grad_norm=.21)] + rows[3:]
    save(current, replay)
    check = compare_training(original, current, 2)
    assert check["replayed"] == 1 and check["committed"] == 2
    assert check["max_abs"]["grad_norm"] == pytest.approx(.01)
    assert check["max_abs"]["kl"] == 0 and check["first_change"] == {"grad_norm": 3}
    subset = compare_training(current, original, 0, through=2)
    assert subset["replayed"] == 2 and not subset["first_change"]
    with pytest.raises(ValueError, match="prefix"):
        compare_training(current, original, 0, through=4)
    for bad in (rows[:2], [rows[1], *rows[1:]], [dict(rows[0], kl=.22), *rows[1:]]):
        save(current, bad)
        with pytest.raises(ValueError):
            compare_training(original, current, 2)
    for field in ("batch_start", "tokens", "step", "lr", "teacher_nll", "top1"):
        save(current, rows[:2]+[dict(rows[2], **{field: 0 if field != "top1" else float("nan")})])
        with pytest.raises(ValueError):
            compare_training(original, current, 2)


def test_deterministic_distillation_pins_blas_and_strict_backward(monkeypatch):
    import os
    import torch
    from tools.loyal.forward import deterministic_training
    from tools.loyal.evidence import check_training_mode

    before = torch.get_deterministic_debug_mode()
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    try:
        config = deterministic_training()
        assert torch.are_deterministic_algorithms_enabled()
        assert not torch.is_deterministic_algorithms_warn_only_enabled()
        assert config["cublas_workspace_config"] == os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
        train = dict(config, args={"deterministic": True})
        check_training_mode(train, "det")
        check_training_mode({}, "standard")
        check_training_mode({"args": {"deterministic": False}}, "repeat")
        for change in [dict(cublas_workspace_config="other"), dict(deterministic=False), dict(args={})]:
            with pytest.raises(ValueError, match="mode"):
                check_training_mode(dict(train, **change), "det")
        for mode in ("standard", "repeat", "../invalid"):
            with pytest.raises(ValueError, match="mode"):
                check_training_mode(train, mode)
        monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
        monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
        with pytest.raises(RuntimeError, match="CUDA"):
            deterministic_training()
    finally:
        torch.set_deterministic_debug_mode(before)


def test_fresh_training_comparison_checks_tensor_values_metadata_and_separate_outputs(tmp_path):
    from safetensors.torch import save_file
    import torch
    from tools.loyal.replay_compare import compare_master, file_match

    a, b = tmp_path / "a", tmp_path / "b"
    meta = dict(run_id="test", step="64", source_sha256="parent")
    save_file({"scale": torch.zeros(3)}, a, metadata=meta)
    save_file({"scale": torch.tensor([0., 0., .25])}, b, metadata=meta)
    assert not file_match(a, b)["same_bytes"]
    report = compare_master(a, b, meta)
    assert report == dict(tensors=1, elements=3, changed=1, max_abs=.25)
    with pytest.raises(ValueError, match="metadata"):
        compare_master(a, b, dict(meta, step="128"))
    b.unlink()
    b.symlink_to(a)
    with pytest.raises(ValueError, match="independent"):
        file_match(a, b)
    b.unlink()
    b.write_bytes(a.read_bytes())
    assert file_match(a, b)["same_bytes"]
    assert compare_master(a, b, meta)["changed"] == 0


@pytest.mark.parametrize("stratified", [False, True])
def test_deterministic_replay_checks_independent_inputs_weights_and_gradients(tmp_path, stratified):
    import hashlib
    import json
    import shutil
    import numpy as np
    import torch
    from safetensors.torch import save_file
    from tools.loyal.compare import digest
    from tools.loyal.replay_compare import compare_runs
    from tools.loyal.summarize import save

    a, b = tmp_path / "a", tmp_path / "b"
    variant = "h1024-balanced-expanded"
    prefix = f"{variant}-det" + ("-stratified48" if stratified else "")
    tag = f"{prefix}-q1"
    folder = a / f"{prefix}-qad"
    folder.mkdir(parents=True)
    steps = 48 if stratified else 1
    tokens = np.arange(steps * 8, dtype=np.int32).reshape(-1, 4)
    (a / "cache/data").mkdir(parents=True)
    np.save(a / "cache/data/train.npy", tokens)
    teacher = dict(teacher_id="t", train_tokens_sha256=hashlib.sha256(tokens).hexdigest(),
                   all_ids_match=True, shards=1)
    save(a / "cache/cache-check.json", {"teacher": teacher})
    (a / "cache/teacher").mkdir()
    for file in ("dev", "test", "head", "000000"):
        (a / "cache/teacher" / f"{file}.safetensors").write_text(file)
    for name in ("h1024-top", variant, tag):
        model = a / f"{name}.gguf"
        model.write_text(name)
        save(model.with_suffix(".json"), {"sha256": digest(model)})
    audits = []
    for key in ("full", "agent", "when"):
        audit = a / f"overlap-{key}.json"
        save(audit, dict(train_tokens_sha256=teacher["train_tokens_sha256"],
                         matching_rows={}, complete_prompt_matches=[]))
        audits.append(digest(audit))
    source = digest(a / f"{variant}.gguf")
    config = dict(teacher_id="t", steps=steps, batch=2, overlap_sha256=audits, skipped_batch_starts=[],
                  source_sha256=source, deterministic=True, cublas_workspace_config=":4096:8",
                  starts_sha256=hashlib.sha256(np.arange(0, len(tokens), 2, dtype="<i8")).hexdigest())
    options = dict(deterministic=True)
    if stratified:
        from collections import Counter
        origins = ["chat"] * 64 + ["tools"] * 12 + ["smol-constraints"] * 12 + ["code"] * 8
        np.save(a / "cache/data/origins.npy", np.array(origins))
        save(a / "cache/data/blocks.json", {"train_sequences": Counter(origins)})
        config.update(expanded_data_sha256="pooled", origins_sha256=digest(a / "cache/data/origins.npy"),
                      stratified_initial=32, stratified_steps=48, stratified_quota=dict(constraints=6, tools=6, other=4))
        options["stratified_steps"] = 48
    run_id = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    save(folder / "run.json", dict(config, args=dict(shard_size=len(tokens), deterministic=True), run_id=run_id))
    history = dict(step=1, batch_start=0, tokens=8, lr=.001, teacher_nll=1., grad_norm=1., top1=.5, kl=.25, nll=.4)
    (folder / "train.jsonl").write_text(json.dumps(history)+"\n")
    save(folder / "dev-00001.json", {"kl": .2})
    meta = dict(run_id=run_id, source_sha256=source, step="1")
    snap = folder / "step-00001.safetensors"
    save_file({"scale": torch.zeros(2)}, snap, metadata=meta)
    save(a / f"{tag}.json", dict(meta, weights_sha256=digest(snap), output_sha256=digest(a / f"{tag}.gguf")))
    shutil.copytree(a, b)
    report = compare_runs(a, b, variant, 1, **options)
    assert report["identical"] and report["candidate"] == tag and len(report["teacher_files"]) == 4
    (b / folder.name / "train.jsonl").write_text(json.dumps(dict(history, grad_norm=.95))+"\n")
    drift = compare_runs(a, b, variant, 1, **options)
    assert not drift["identical"] and drift["history"]["first_change"] == {"grad_norm": 1}


def test_resume_checks_every_original_byte_including_settings_before_accepting_new_rows(tmp_path):
    from tools.loyal.resume_audit import compare_prefixes

    saved, live = tmp_path / "saved", tmp_path / "live"
    for p in (saved, live):
        p.mkdir()
        (p / "task.jsonl").write_text('{"key":"a"}\n')
        (p / "task.settings.json").write_text('{"sha256":"model"}\n')
    (live / "task.jsonl").write_text('{"key":"a"}\n{"key":"b"}\n')
    stats = compare_prefixes(saved, live)
    assert stats["task.jsonl"]["rows"] == 1
    assert stats["task.jsonl"]["model_sha256"] == "model"
    for bad in ('{"key":"c"}\n', '{"key":"a"}\n{"key":"a"}\n', '{"key":"a"}\n{'):
        (live / "task.jsonl").write_text(bad)
        with pytest.raises(ValueError):
            compare_prefixes(saved, live)
    (live / "task.jsonl").write_text('{"key":"a"}\n')
    (live / "task.settings.json").write_text('{"sha256":"wrong"}\n')
    with pytest.raises(ValueError):
        compare_prefixes(saved, live)


def test_resume_saves_the_interrupted_tail_and_never_skips_missing_optimiser_steps(tmp_path):
    import json
    from tools.loyal.distill import reconcile_history

    f = tmp_path / "train.jsonl"
    committed = "".join(json.dumps(dict(step=i))+"\n" for i in (1, 2))
    interrupted = committed + '{"step":3}\n{"ste'
    f.write_text(interrupted)
    archive = reconcile_history(tmp_path, 2)
    assert f.read_text() == committed
    assert archive.read_text() == interrupted
    assert reconcile_history(tmp_path, 2) is None
    with pytest.raises(ValueError, match="history"):
        reconcile_history(tmp_path, 3)
    f.write_text('{"step":1}\n{"step":1}\n')
    with pytest.raises(ValueError, match="history"):
        reconcile_history(tmp_path, 2)
    assert archive.read_text() == interrupted


def test_when2call_changes_offered_tools_not_labels_and_summarizes_same_question_pairs():
    from tools.loyal.arc import when_rows, choice_prompt, report

    options = dict(direct="Done", tool_call='{"name":"run"}', request_for_info="Which?", cannot_answer="I cannot")
    available = dict(source_id="live_13-4", tools=['{"name":"run"}'], question="Please run.",
                     correct_answer="tool_call", answers=options, orig_tools=["hidden"], target_tool="hidden")
    absent = dict(available, source_id="live_13-0", tools=[], correct_answer="cannot_answer")
    extra = dict(available, source_id="live_13-3", question="Please", correct_answer="request_for_info")
    rows = list(when_rows([absent, available, extra]))
    assert len(rows) == 3 and rows[0]["choices"] == rows[1]["choices"]
    assert rows[0]["id"] == "live_13/cannot_answer" and rows[1]["id"] == "live_13/tool_call"
    prompts = [choice_prompt(r, "when") for r in rows]
    assert "hidden" not in str(prompts) and "live_13" not in str(prompts)
    assert prompts[0][0] != prompts[1][0] and prompts[0][-1] != prompts[1][-1] and prompts[0][1] == "root ::= [ABCD]"
    items = [dict(key=r["id"], answer=p[-1], choice=p[-1] if i < 2 else prompts[1][-1], same_options=r["same_options"])
             for i, (r, p) in enumerate(zip(rows, prompts))]
    result = report(items, set(), "when")
    assert result["all"] == {"questions": 3, "correct": 2}
    assert result["both"] == {"questions": 1, "correct": 1}
    assert result["matched_options"] == {"questions": 1, "correct": 1}
    assert result["all_three"] == {"questions": 1, "correct": 0}
    assert result["decisions"]["request_for_info"]["tool_call"] == 1
    with pytest.raises(ValueError, match="pair"):
        list(when_rows([dict(absent, question="changed"), available]))


def test_when2call_bootstrap_resamples_complete_source_groups():
    from tools.loyal.recovery import cluster_pair

    keys = ("a/call", "a/absent", "b/call", "b/absent", "b/request")
    first = dict(zip(keys, (True, True, False, False, False)))
    second = dict(zip(keys, (False, False, True, True, True)))
    report = cluster_pair(first, second)
    assert report["clusters"] == 2 and report["n"] == 5 and report["delta"] == pytest.approx(-.2)
    assert report["ci95"] == [-1., 1.]
    with pytest.raises(ValueError, match="keys"):
        cluster_pair(first, {"x": True})


def test_action_fields_use_next_token_positions_preserve_multiline_values_and_exclude_markup(tmp_path):
    import hashlib
    import json
    from types import SimpleNamespace
    import numpy as np
    from tools.loyal.actions import spans, update

    class Characters:
        def decode(self, ids, **kw):
            return "".join(map(chr, ids))

        def encode(self, text, **kw):
            return SimpleNamespace(ids=list(map(ord, text)), offsets=[(i, i+1) for i in range(len(text))])

    action = ("<tool_call>\n<function=foo>\n<parameter=city>\nNew\nYork\n</parameter>\n"
              "</function>\n</tool_call>")
    text = "XY" + action + "Zok"
    ids = np.array(list(map(ord, text)))
    labels = np.array([1] + [4]*len(action) + [1, 5, 3, 0])
    positions = list(spans(ids, labels, Characters(), "tool_plain"))
    assert [(k, text[a+1:b+1]) for k, a, b in positions] == [
        ("starts_call", "<"), ("function", "foo"), ("parameter", "city"), ("value", "New\nYork"),
        ("starts_text", "o")]
    preds = np.roll(ids, -1)
    student = preds.copy()
    student[text.index("York")-1] = ord("Z")
    student[-3] = ord("<")
    totals = {}
    update(totals, positions, ids, student, preds, ord("<"))
    assert totals["value"]["tokens"] == 8 and totals["value"]["token_hits"] == 7
    assert totals["value"]["exact"] == 0 and totals["value"]["teacher_exact"] == 1
    assert totals["starts_text"]["predicted_call"] == 1 and totals["function"]["exact"] == 1
    labels[0] = 3
    assert "starts_call" not in [k for k, _, _ in spans(ids, labels, Characters(), "tool_plain")]
    assert list(spans(ids[-4:], labels[-4:], Characters(), "no_tool")) == [("no_tool", 1, 2)]

    from tools.loyal.actions import mark_literals, value_literals
    values = ["true", "false", "True", "false positive", "null", '"true"']
    examples = [action.replace("New\nYork", value) for value in values]
    width = max(map(len, examples)) + 2
    tokens = np.zeros((len(examples), width), dtype=np.int32)
    labels = np.zeros_like(tokens, dtype=np.uint8)
    for i, text in enumerate(examples):
        tokens[i, 1:len(text)+1] = list(map(ord, text))
        labels[i, :len(text)] = 4
    assert value_literals(tokens, labels, Characters()) == dict(
        values=6, literals={"true": 1, "false": 1, "True": 1}, rows_with_literals=3)
    marked = mark_literals(tokens, labels, Characters(), category=6)
    for i, value in enumerate(values):
        predicted = np.flatnonzero(marked[i] == 6) + 1
        assert "".join(map(chr, tokens[i, predicted])) == (value if i in (0, 1, 4) else "")
    assert np.array_equal(labels, np.where(marked == 6, 4, marked))
    from tools.loyal.distill import focus_inputs
    np.save(tmp_path / "labels.npy", labels)
    info = dict(labels_sha256=hashlib.sha256(labels).hexdigest(),
                train_tokens_sha256=hashlib.sha256(tokens).hexdigest())
    (tmp_path / "blocks.json").write_text(json.dumps(info))
    computed, config = focus_inputs(tmp_path, tokens, literal_tokenizer=Characters())
    assert np.array_equal(marked, computed) and np.array_equal(labels, np.load(tmp_path / "labels.npy"))
    assert config["literal_loss"] and config["categories"][6] == "literal"
    assert config["loss_weights"][6] == 64 and config["nll_fractions"][6] == 1
    assert config["labels_sha256"] == info["labels_sha256"]
    assert config["literal_labels_sha256"] == hashlib.sha256(marked).hexdigest()
    with pytest.raises(ValueError):
        focus_inputs(tmp_path, tokens, uniform_kl=True, literal_tokenizer=Characters())
    labels[0] = 1
    assert value_literals(tokens, labels, Characters())["values"] == 5
    assert not (mark_literals(tokens, labels, Characters(), category=6)[0] == 6).any()


def test_focus_metrics_can_collect_argmax_predictions_without_changing_the_loss():
    import torch
    from tools.loyal.metrics import distribution_metrics

    ids = torch.tensor([[0, 2, 1, 1]])
    head = torch.eye(3)
    other = head.flip(0)
    labels = torch.tensor([[1, 5, 3, 0]], dtype=torch.uint8)
    args = (head[ids], head, head[ids], other, ids)
    before, _ = distribution_metrics(*args, chunk=3, focus=labels)
    observed = []
    after, _ = distribution_metrics(*args, chunk=3, focus=labels, predictions=observed)
    assert before == after
    assert torch.cat(observed, dim=1).tolist() == [[0, 2, 1, 1], [2, 0, 1, 1]]


def test_complete_agent_run_merges_only_matching_nonoverlapping_shards(tmp_path):
    import hashlib
    import json
    from tools.loyal.agent import read_shards
    from tools.loyal.instructions import cached_answers

    model = tmp_path / "test.gguf"
    model.write_bytes(b"candidate")
    settings = dict(model=str(model), seed=38, parallel=4)
    prompts = [("a", [1, 2]), ("b", [3, 4]), ("c", [5, 6])]
    files = [tmp_path / "one.jsonl", tmp_path / "two.jsonl"]
    for path, tasks in zip(files, [prompts[:2], prompts[2:]], strict=True):
        cached_answers(path, settings, tasks)
        path.write_text("".join(json.dumps(dict(key=k)) + "\n" for k, _ in reversed(tasks)))
    expected = dict(settings, sha256=hashlib.sha256(b"candidate").hexdigest())
    assert read_shards(files, prompts, expected) == [{"key": k} for k, _ in prompts]
    with pytest.raises(ValueError):
        read_shards([files[0], files[0]], prompts, expected)
    with pytest.raises(ValueError):
        read_shards(files[:1], prompts, expected)
    with pytest.raises(ValueError):
        read_shards(files, prompts, dict(expected, seed=42))
    with pytest.raises(ValueError):
        read_shards(files, [("a", [1, 3]), *prompts[1:]], expected)
