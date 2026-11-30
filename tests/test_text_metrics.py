import pandas as pd

from tinycxr.bpe import BPETokenizer
from tinycxr.data import load_studies, split_studies
from tinycxr.labeler import label_report
from tinycxr.metrics import all_metrics, corpus_bleu, rouge_l
from tinycxr.text import clean_report


def test_clean_report():
    s = "1. The heart is normal. XXXX. No effusion.. 2. A 2.5 cm nodule; stable."
    assert clean_report(s) == "the heart is normal . no effusion . a 2.5 cm nodule ; stable ."
    assert clean_report(None) == ""


def test_bpe_roundtrip():
    texts = ["the heart is normal in size .", "no pleural effusion or pneumothorax .",
             "the lungs are clear .", "heart size is normal ."] * 5
    tok = BPETokenizer.train(texts, vocab_size=80)
    for t in texts[:4] + ["unseen words zzz ."]:
        assert tok.decode(tok.encode(t)) == t or "<unk>" in tok.decode(tok.encode(t))
    ids = tok.encode(texts[0])
    assert ids[0] == tok.bos_id and ids[-1] == tok.eos_id


def test_bleu_rouge_perfect_and_zero():
    refs = ["no acute cardiopulmonary abnormality .", "small left pleural effusion ."]
    assert abs(corpus_bleu(refs, refs)["bleu4"] - 1) < 1e-9
    assert abs(rouge_l(refs, refs) - 1) < 1e-9
    assert corpus_bleu(["zzz yyy"] * 2, refs)["bleu1"] == 0


def test_labeler_negation():
    pos = label_report(clean_report("Heart is enlarged. Small left pleural effusion. No pneumothorax."))
    assert pos["cardiomegaly"] and pos["pleural_effusion"] and not pos["pneumothorax"]
    neg = label_report(clean_report("No focal consolidation, pleural effusion, or pneumothorax. Heart is not enlarged."))
    assert not any(neg.values())
    mixed = label_report(clean_report("No evidence of pneumonia but there is basilar atelectasis."))
    assert mixed["atelectasis"] and not mixed["consolidation"]


def test_clinical_efficacy_penalises_template():
    refs = ["heart is enlarged .", "small right pleural effusion .", "the lungs are clear ."] * 10
    template = ["the lungs are clear ."] * len(refs)
    m = all_metrics(template, refs)
    assert m["ce_micro_f1"] == 0 and m["distinct_reports"] < 0.1
    assert all_metrics(refs, refs)["ce_micro_f1"] == 1


def test_load_and_split(tmp_path):
    rep = pd.DataFrame({
        "uid": [1, 2, 3, 4], "MeSH": ["normal"] * 4, "Problems": ["normal", "Cardiomegaly", "normal", "normal"],
        "image": [""] * 4, "indication": [""] * 4, "comparison": [""] * 4,
        "findings": ["The lungs are clear. No effusion.", "Heart is enlarged.", None, "Lungs clear XXXX."],
        "impression": ["Normal chest.", "Cardiomegaly.", "Normal.", "Normal chest x-XXXX."],
    })
    proj = pd.DataFrame({"uid": [1, 1, 2, 3, 4], "filename": ["1_f.png", "1_l.png", "2_f.png", "3_f.png", "4_l.png"],
                         "projection": ["Frontal", "Lateral", "Frontal", "Frontal", "Lateral"]})
    rep.to_csv(tmp_path / "indiana_reports.csv", index=False)
    proj.to_csv(tmp_path / "indiana_projections.csv", index=False)
    studies = load_studies(tmp_path)
    # uid 3 has no findings, uid 4 has no frontal image
    assert [s.uid for s in studies] == ["1", "2"]
    assert studies[0].lateral == "1_l.png" and studies[1].lateral is None
    assert studies[0].report == "the lungs are clear . no effusion . normal chest ."
    sp = split_studies(studies * 1, seed=0)
    assert sum(len(v) for v in sp.values()) == 2
