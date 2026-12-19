"""Build the research manuscript from the official MDPI AI Word template."""
import io
import json
import math
import sys
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests
import re
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

root = Path(__file__).resolve().parent
template = root / "data/ai-template.dot"
if not template.exists():
    template.parent.mkdir(exist_ok=True)
    reply = requests.get("https://mdpi-res.com/files/word-templates/ai-template.dot", timeout=60)
    reply.raise_for_status()
    template.write_bytes(reply.content)
archive = io.BytesIO()
with zipfile.ZipFile(template) as source, zipfile.ZipFile(archive, "w") as target:
    for part in source.namelist():
        content = source.read(part)
        if part == "[Content_Types].xml":
            content = content.replace(b"wordprocessingml.template.main", b"wordprocessingml.document.main")
        target.writestr(part, content)
doc = Document(archive)
fmt = doc.sections[0]
fmt.page_width, fmt.page_height = Cm(21), Cm(29.7)
fmt.left_margin = fmt.right_margin = Cm(1.27)
fmt.top_margin, fmt.bottom_margin = Cm(2.5), Cm(1.6)
for item in list(doc._element.body):
    if item.tag != qn("w:sectPr"):
        doc._element.body.remove(item)
for element in (fmt.header, fmt.footer, fmt.first_page_footer, fmt.first_page_header):
    for p in element.paragraphs:
        p.clear()
    for table in element.tables:
        table._tbl.getparent().remove(table._tbl)
fmt.header.paragraphs[0].text = "Research manuscript"
for element in (fmt.footer, fmt.first_page_footer):
    p = element.paragraphs[0]
    p.alignment = 2
    page = OxmlElement("w:fldSimple")
    page.set(qn("w:instr"), "PAGE")
    p._p.append(page)

def read(file):
    return json.loads((root / f"{file}.json").read_text(encoding="utf-8-sig"))

def para(value, style="3.1_text"):
    p = doc.add_paragraph(value, style="MDPI_" + style)
    if "heading" in style or "caption" in style:
        p.paragraph_format.keep_with_next = True
    p.paragraph_format.widow_control = True
    return p

def heading(value):
    para(value, "2.1_heading1")

def sub(value):
    para(value, "2.2_heading2")

def table(caption, columns, rows, widths):
    para(caption, "4.1_table_caption")
    t = doc.add_table(rows=0, cols=len(columns))
    t.style = "MDPI_4.1_three_line_table"
    t.alignment = WD_TABLE_ALIGNMENT.RIGHT
    t.autofit = False
    for column, width in zip(t.columns, widths):
        column.width = Cm(width)
    for i, values in enumerate([columns, *rows]):
        row = t.add_row()
        properties = row._tr.get_or_add_trPr()
        properties.append(OxmlElement("w:cantSplit"))
        if i == 0:
            properties.append(OxmlElement("w:tblHeader"))
        for j, (cell, value) in enumerate(zip(row.cells, values)):
            cell.width = Cm(widths[j])
            p = cell.paragraphs[0]
            p.style = "MDPI_4.2_table_body"
            p.paragraph_format.left_indent = Cm(0)
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.keep_with_next = i < len(rows)
            p.alignment = 0 if j == 0 else 1
            run = p.add_run(str(value))
            run.bold = i == 0
            run.font.size = Pt(9)

def figure(filename, caption):
    p = para("", "5.2_figure")
    p.paragraph_format.left_indent = Cm(4.4)
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(root / "figures" / filename), width=Cm(13.2))
    para(caption, "5.1_figure_caption").paragraph_format.keep_with_next = False

def percentage(k, n):
    return f"{100 * k / n:.2f}"

def metrics(label, r):
    n = r["n"]
    return (label, f"{r['top1']}/{n}", percentage(r["top1"], n), r["top3"], f"{r['mrr']:.3f}")

results = read("evaluation8")
paired = read("validated8")
trained = read("training8")
span = read("span_training8")
overlap = read("overlap8")
full, light = read("bench_full"), read("bench_distil")
base_rows = results["google-bert/bert-base-multilingual-cased"]
adapted_rows = results["models/mlm8"]
before = paired["models/mlm8"]
after = paired["models/span8"]
revision, shards = read("digitaluz_manifest")
assert not any(overlap.values())
assert sum(x[1] for x in shards) == 8006337745
assert span["steps"] == 1097 and trained["steps"] == 1136
import mdpi_study as study
title = study.TITLE
doc.core_properties.title = title
doc.core_properties.subject = "Uzbek lexical substitution and gloss retrieval"
doc.core_properties.author = doc.core_properties.last_modified_by = ""
para("Article", "1.1_article_type")
para(title, "1.2_title")
para("Abstract", "1.7_abstract")
para(study.ABSTRACT, "1.7_abstract")
para("Keywords: Uzbek, lexical substitution, masked language modeling, finite-state morphology, multiword expressions, gloss retrieval", "1.8_keywords")
para("", "1.9_line")
heading("1. Introduction")
sub("1.1. Substitution in Uzbek text")
para("A sentence-wide similarity score can remain high when a single replacement changes who acted, when an event began, or how it unfolded. In the corpus example dunyo rekordlari, jahon preserves the established expression for world records, whereas the synonym list places olam first. Lexical substitution treats the surrounding sentence and target position as part of the problem [1].")
para("For sign dictionary lookup, lexical normalization also has practical value. An inflected form may be missing even when the dictionary contains its base form. A multiword entry can represent a unit that should be looked up together. If a suitable headword is unavailable, retaining the surface form allows a downstream system to handle it through fingerspelling.")
sub("1.2. Research questions")
para("Our primary question is whether training BERT to rank candidates inside Uzbek synonym families improves the choice of a different word in context. We compare the joint objective against additional masked language modeling under a matched training budget. We evaluate the original form separately to quantify how much of the signal reflects the writer’s lexical preference. A second question concerns whether the same changes to BERT expand the number of words that can be mapped into an active sign dictionary. The design separates changes in the ranker from changes in the inventory and the rules that govern it.")
heading("2. Related Work")
para("BERT predicts masked tokens from bidirectional context [2]. BERT-based lexical substitution has been studied with context-sensitive generation and candidate ranking [3]. Masked language-model scoring can score one token at a time [4]. Whole-expression masking removes the information carried by visible pieces of the same word or expression. Our experiments distinguish the resulting token-recovery signal from acceptance of a genuinely different word.")
para("UZWORDNET organizes Uzbek word senses [5]. SimRelUz provides human ratings of similarity and relatedness [6], while UzBERT explores monolingual pretraining [7]. These resources motivate dictionary constraints and Uzbek adaptation. We use a local candidate inventory and report the influence of the inventory on the evaluation. Prior benchmark work has shown that annotator judgments on offered candidates can improve reference coverage [8].")
heading("3. Materials and Methods")
sub("3.1. Corpus and evaluation partitions")
para(f"We verified SHA-256 digests for {len(shards)} Parquet files from Digitaluz [9], revision {revision}. The downloaded source occupies 8,006,337,745 bytes. The first 60 manifest entries supply training examples and the last six supply the recovery partition. We stream batches of 512 records from the source, storing counts, identifiers, checkpoints, and results. We retain a single text corpus on disk.")
para("The sampler inspects the first 1800 characters of each document, splits after sentence punctuation, and keeps at most one segment. The selected fragment has 50–240 characters and 9–32 word tokens, including at least eight alphabetic tokens. A Cyrillic-range filter selects predominantly Latin-script fragments. The caps are 800 training fragments and 300 test fragments per shard. A normalized token-sequence digest excludes exact duplicates. A record ID and a sentence hash reproduce each test fragment. The audit found zero exact sentence overlaps between the selected training and evaluation sentences. Passage truncation, source ordering, and selection for available lexical candidates can affect the distribution.")
para("Closed-set recovery includes the original form and other forms from the same lexical family. The target identity is available when the dictionary shortlist is constructed. In the separate substitution task we remove the original form and score agreement with accepted alternatives. Its 18 sentences come from Digitaluz and use local reference lists. Digitaluz provides the source text. The acceptability labels were assigned separately and were available during development. Neither experiment contains synthetic sentences.")
sub("3.2. Dictionary n-grams and the reverse finite-state analyser")
para("The sign dictionary contains 1369 distinct source entries and 1362 keys after case and apostrophe normalization. Entries contain up to five words. At each word boundary, the scanner tries contiguous windows from the longest down to the shortest, stopping at punctuation. For each window it checks the exact key, then tries inflection analyses and rechecks the resulting phrase against the dictionary. This operation locates a character span. BERT continues to use its pretrained WordPiece tokenizer.")
para("The reverse automaton accepts selected case, possessive, and plural endings in that order. A separate branch covers selected verbal endings. Each accepting path requires a known base or dictionary phrase. Surface forms with direct lexical support take priority within a given window. The output retains the form, lemma, suffix chain, offsets, and lookup route. The supported rules cover a subset of Uzbek morphology. This study measures coverage rather than agreement with expert lemma annotations.")
sub("3.3. BERT MLM training and candidate scoring")
para("We updated the last four blocks and the prediction-head transformation of multilingual BERT. Stage 1 ran for 1136 AdamW updates on 36,342 passages, with batch size up to 32, sequence limit 96, learning rate 10⁻⁵, gradient norm limit 1, and seed 37. Token IDs above 103 were each masked with probability 0.15. Cross-entropy was computed at masked positions. The GPU was an NVIDIA RTX 3090 and training used bfloat16 autocast.")
para(f"Stage 2 starts from the Stage 1 weights and uses seed 38, a sequence limit of 128, and learning rate 5 × 10⁻⁶. One dictionary span was selected per eligible passage. Multiword matches took priority when present. The model trained for {span['steps']} updates on {span['n']} masked spans, including {span['multi']} multiword spans from the training partition. Character offsets marked all WordPiece positions overlapping a span and those positions were masked together. Figure 1 shows the logged training losses for the two stages.")


def plot_learning():
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.3), layout="constrained")
    for ax, data, color, label in zip(axes, [trained, span], ["#17677B", "#94432D"],
                                     ["A   Token masking", "B   Dictionary-span masking"]):
        y = np.asarray(data["loss"])
        ax.plot(np.arange(1, len(y)+1), y, lw=.6, alpha=.25, color=color)
        ax.plot(np.arange(25, len(y)+1), np.convolve(y, np.ones(25)/25, "valid"), lw=1.5, color=color)
        ax.set(title=label, xlabel="Training update", ylabel="Cross-entropy")
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(root/"figures/mdpi_learning.png", dpi=250)
    plt.close(fig)

plot_learning()
figure("mdpi_learning.png", "Figure 1. Training cross-entropy for each update (light) and its 25-update moving average (dark). Masking policies differ between stages.")
para("A candidate c consisting of m WordPieces is scored by the mean log probability of its pieces. Sequential masking hides one piece at a time in the revised sentence. Simultaneous masking hides them all on the same pass. These are contextual ranking scores. We assess their agreement with the reference answers empirically.")
para("We additionally count neighbor patterns during training. Given left word l and right word r, the context score is G(c) = 0.25 log(1 + f(l,c)) + 0.25 log(1 + f(c,r)) + 0.50 log(1 + f(l,c,r)). We add 0.30 G(c) to the MLM score. Coefficients were chosen heuristically. The normalized setup uses a short suffix list when constructing training counts and finite-state analysis at inference, so its effect includes an asymmetry in preprocessing.")
sub("3.4. Embedding retrieval, gloss output and timing")
para("We encode normalized dictionary headwords once using paraphrase-multilingual-MiniLM-L12-v2 [10] and cache their normalized mean-pooled vectors. The cache key includes the vocabulary and model revision. For unknown forms, a synonym is licensed only if it appears both in the synonym inventory and the sign dictionary. When ranking licensed alternatives, the full gloss system adds twice their semantic cosine similarity to their whole-mask BERT score. With multiple licensed candidates, a cosine threshold of 0.78 applies. The lightweight system uses multilingual DistilBERT [11] without the sentence encoder. Unlicensed nearest neighbors remain diagnostic suggestions.")
para("The system outputs recognized glosses in uppercase and preserves unsupported surface forms in lowercase. The token trace records the stripped suffixes and the spelling of unmatched forms. The original dictionary defines the inventory in Sections 4.1–4.4. Section 4.8 isolates the effect of a separate project inventory and contextual rules.")
para("On an AMD Ryzen 9 7950X, each model ran in a separate process with two PyTorch computation threads. After one warm-up pass, three passes over the 18 substitution cases produced 54 scoring timings per model. These timings include tokenization. We report median time, the 52nd ordered observation as empirical P95, and process resident memory after scoring. The full model in this comparison is Stage 1 mBERT. The distilled model is its standard pretrained checkpoint. The timing therefore compares deployable configurations and combines differences in architecture and adaptation.")
study.methods(sub, para, read)
heading("4. Experimental Results")
sub("4.1. Recovery with sequential masking")
para("Table 3 holds the targets and candidates fixed. Compared with the initial model, Stage 1 produced 43 additional correct first choices. Adding surface counts yielded a further 51 correct choices. Using normalized counts reduced that result by three cases. Top-3 saturates when a target has three or fewer candidates, so MRR and first-choice agreement help distinguish the rankers.")
methods = ["MLM only", "with surface counts", "with normalized counts"]
table("Table 3. Original-form recovery on 1404 Digitaluz sentences. Top-3 reports a count.",
      ["Configuration", "Top-1", "%", "Top-3", "MRR"],
      [metrics(f"{name} {label}", r) for name, rows in [("Base", base_rows), ("Stage 1", adapted_rows)]
       for label, r in zip(methods, rows)], [6.0, 2.0, 1.55, 1.8, 1.7])
sub("4.2. Substitution on naturally occurring text")
para("On the exploratory substitution set (Table 4), the first dictionary entry and the adapted sequential scorer each yielded 15 accepted answers. The sentence-only embedding ranker yielded 14, while summing its rank with the normalized MLM rank yielded 15. One case changes the proportion by 5.56 percentage points. No controlled test with multiple independent Uzbek-language annotators has yet been conducted.")
table("Table 4. Alternative selection on 18 Digitaluz sentences. The source word is excluded.",
      ["Configuration", "Top-1", "%", "Top-3", "MRR"],
      [metrics(label, r) for label, r in zip(["Stage 1 MLM", "with surface counts", "with normalized counts",
         "Sentence encoder", "Combined ranks"], results["synonyms"])], [6.0, 2.0, 1.55, 1.8, 1.7])
sub("4.3. Recovery under simultaneous masking")
def span_row(label, row):
    r, s, p = row["recovery"], row["synonyms"], row["phrases"]
    return (label, f"{r['top1']}/{r['n']}", f"{s['top1']}/{s['n']}",
            f"{p['exact']}/{p['spans']}", f"{p['token_hits']}/{p['tokens']}")
gains, losses = paired["paired"]["gained"], paired["paired"]["lost"]
p_value = min(1, 2 * sum(math.comb(gains+losses, i) for i in range(min(gains, losses)+1)) / 2**(gains+losses))
para(f"Table 5 and Figure 2 compare the two checkpoints. Stage 2 improved constrained recovery by 55 cases under the same simultaneous masking policy. In paired observations, {gains} changed from incorrect to correct and {losses} changed in the opposite direction. The two-sided exact McNemar p-value was {p_value:.3g} under the assumption of independent pairs. Dependence within source domains or lexical families can make this estimate optimistic. Whole-phrase recovery gained 31 cases. First-choice substitution remained at 11/18.")
table("Table 5. Saved checkpoint comparison using simultaneous masking.",
      ["Checkpoint", "Recovery", "Alternative", "Whole phrase", "Pieces"],
      [span_row("Stage 1", before), span_row("Stage 2", after)], [3.5, 2.7, 2.3, 2.4, 2.2])
fig, ax = plt.subplots(figsize=(8.5, 3.3), layout="constrained")
for j, (row, color) in enumerate([(before,"#17677B"),(after,"#94432D")]):
    r, s, p = row["recovery"], row["synonyms"], row["phrases"]
    vals = [100*r["top1"]/r["n"], 100*s["top1"]/s["n"], 100*p["exact"]/p["spans"], 100*p["token_hits"]/p["tokens"]]
    bars = ax.barh(np.arange(4)+.35*j, vals, .32, color=color, label=f"Stage {j+1}")
    ax.bar_label(bars, fmt="%.1f", padding=4)
ax.set(yticks=np.arange(4)+.175, yticklabels=["Original form","Alternative","Whole phrase","Individual piece"],
       xlim=(0,100), xlabel="Correct predictions (%)")
ax.invert_yaxis()
ax.spines[["top","right"]].set_visible(False)
ax.legend(loc="lower right", frameon=False)
fig.savefig(root/"figures/mdpi_ablation.png", dpi=250)
plt.close(fig)
figure("mdpi_ablation.png", "Figure 2. Performance of the two checkpoints under identical simultaneous masking. Each pair uses the same evaluation items.")
sub("4.4. Lexical coverage and deployment cost")
coverage = []
for name, key in [("Unigram exact", "(1, False)"), ("Longest exact", "(None, False)"),
                  ("Longest + finite-state", "(None, True)")]:
    r = results[key]
    matched = r["exact"] + r.get("fsm",0)
    coverage.append((name, matched, r["unknown"], r["multi"], percentage(matched, matched+r["unknown"])))
para("Table 7 summarizes direct lookup. Of 25,995 word positions, 3620 matched in unigram mode and 6326 matched when the analyser was enabled. A multiword span contributes its length to coverage and one event to the multiword count. The increase measures lexical recognition. A gloss can still be inappropriate for the intended sense.")
table("Table 7. Direct lexical coverage on the held-out recovery sentences.",
      ["Lookup", "Matched", "Unmatched", "Multiword", "%"], coverage, [4.2, 2.15, 2.2, 2.35, 2.2])
def speed_row(label, r):
    return (label, f"{r['params']/1e6:.1f}", f"{r['median']:.1f}", f"{r['p95']:.1f}", round(r["rss"]), f"{r['correct']}/18")
para(f"In the first timing session (Table 8), DistilBERT reduced median CPU scoring time by {100*(1-light['median']/full['median']):.1f}% and process memory by {full['rss']-light['rss']:.0f} MiB. The end-to-end gloss path has a different workload. Most units were matched directly or retained for fingerspelling, with only two successful synonym replacements across the 18 inputs. Phone and embedded hardware performance remain unmeasured.")
table("Table 8. CPU scoring costs. Parameters are in millions, times in ms, and RSS in MiB.",
      ["Model", "Params", "Median", "P95", "RSS", "Top-1"],
      [speed_row("Stage 1 mBERT", full), speed_row("DistilBERT", light)], [4.0, 1.7, 2.0, 1.65, 1.65, 2.1])


study.results(sub, para, table, read, root, figure)
heading("5. Discussion")
sub("5.1. Context, coverage and the choice of a masking policy")
para("The two sets of results answer different application questions. Recovery quantifies whether the ranking preserves an observed form given a dictionary shortlist. Substitution assesses agreement with accepted replacements. Surface n-grams added local evidence for recovery, whereas the same weighting had no effect on the 18 first-choice substitution decisions. This contrast is consistent with the difference between matching a corpus attestation and choosing a substitute with acceptable meaning.")
para("The matched training experiment changes the interpretation of the large increase after Stage 2. Continued targeted exposure explains most of the increase in original-form recovery. Ranking provides a smaller additional benefit in each panel. In contrast, when the writer’s choice is removed, the held-out attestation test gives little evidence that the extra ranking term reliably improves alternative selection. The training target rewards the writer’s choice, which can penalize equally acceptable synonyms. An objective with multiple accepted alternatives per occurrence would test whether that conflict can be reduced.")
para("The strongest count control provides a useful diagnostic. It performs well on the recovery and attestation endpoints and receives only four accepted choices in the 12 discriminating probe cases. The default joint BERT checkpoint receives nine. The probe is small and familiar to the developers. This discrepancy motivates an independently judged comparison enriched for ambiguous contexts where local frequency and the contextual ranker disagree.")
sub("5.2. Scope and limitations")
para("Coverage counts cannot establish the grammatical validity of gloss sequences. We observed a large increase from finite-state lookup, but the study contains no independent annotations of correct lemmas or sign-language gloss sequences. We report output in input order. Inflections and punctuation can encode information that must be handled downstream. The lowercase representation exposes unmatched words so their spelling can be rendered explicitly.")
para("The first two stages each used one run. The three final-stage repetitions share both earlier checkpoints. The short source passages and limited dictionaries restrict the generality of these comparisons. The heuristic Latin-script test is not a language identifier. Exact hash checks verify the reported partitions but do not quantify paraphrase or near-duplicate leakage. The 18 reference lists were reused during development, so their results are descriptive. A larger blind annotation study should include target-sense ambiguity, context-sensitive substitutions, agreement between reviewers and domain-level reporting.")
heading("6. Conclusions")
para("Training BERT to compare members of the same Uzbek synonym family improved original-word recovery over equal-budget MLM adaptation by 3.54 points on the original panel and 1.34 points on new documents. A frequency-based control remained stronger on both panels. When the task required a different word, a three-run comparison showed no average advantage of the ranking term on one-sided corpus evidence and an uncertain effect with two neighbors. The best local probe results tied dictionary order. Independent assessment of meaning preservation is the next requirement for a semantic claim.")
para("The gloss experiment located a different constraint. Under an unchanged dictionary, changing the model weights did not expand coverage. The four additional entries and context rules raised overall coverage from 25.55% to 26.71%. The explicit handling of rivojlanib borish illustrates how grammatical interpretation, inventory membership and a decision to retain unsupported words can be audited separately. The resulting output is a lexical aid for subsequent review by signers.")
para("Data Availability Statement. The Digitaluz source and the release revision are listed in the manifest. The repository provides scripts, checksums and aggregate results. Local synonym and sign dictionaries, substitution annotations and trained weights are required to reproduce all predictions and runtime experiments. Code: https://github.com/Dilsamtuit/Bert-MLM-sinonim", "6.2_back_matter")
para("Use of generative AI. OpenAI Codex assisted with software implementation, experiment execution, literature retrieval and drafting. All experimental counts in the tables derive from the saved runs or corpus queries. Independent language and sign expert review remains outstanding.", "6.2_back_matter")
heading("Abbreviations")
para("FSM, finite-state machine. MLM, masked language model. MRR, mean reciprocal rank. P95, 95th percentile. RSS, resident set size. SBERT, Sentence-BERT.")
heading("Appendix A. Reproducibility")
para("The verified manifest and random seeds reproduce the source partition. Record identifiers and sentence hashes are generated locally. The model weight SHA-256 fingerprints below identify the checkpoints loaded for the paired test.")
para("Stage 1: " + before["sha256"])
para("Stage 2: " + after["sha256"])
heading("References")
references = [
    "McCarthy, D.; Navigli, R. SemEval-2007 Task 10: English Lexical Substitution Task. ACL Anthology, 2007. https://aclanthology.org/S07-1009/",
    "Devlin, J.; Chang, M.-W.; Lee, K.; Toutanova, K. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL, 2019. https://doi.org/10.18653/v1/N19-1423",
    "Zhou, W.; Ge, T.; Xu, K.; Wei, F.; Zhou, M. BERT-based Lexical Substitution. ACL, 2019. https://doi.org/10.18653/v1/P19-1328",
    "Salazar, J.; Liang, D.; Nguyen, T.Q.; Kirchhoff, K. Masked Language Model Scoring. ACL, 2020. https://doi.org/10.18653/v1/2020.acl-main.240",
    "Agostini, A. et al. UZWORDNET: A Lexical-Semantic Database for the Uzbek Language. Global Wordnet Conference, 2021. https://aclanthology.org/2021.gwc-1.2/",
    "Salaev, U.; Kuriyozov, E.; Gómez-Rodríguez, C. SimRelUz: Similarity and Relatedness Scores as a Semantic Evaluation Dataset for Uzbek Language. SIGUL, 2022. https://aclanthology.org/2022.sigul-1.26/",
    "Mansurov, B.; Mansurov, A. UzBERT: pretraining a BERT model for Uzbek. arXiv, 2021. https://arxiv.org/abs/2108.09814",
    "Lee, M. et al. Swords: A Benchmark for Lexical Substitution with Improved Data Coverage and Quality. NAACL, 2021. https://aclanthology.org/2021.naacl-main.345/",
    "Digitaluz. Uzbek Language Corpus. https://huggingface.co/datasets/Digitaluz/uzbek-language-corpus",
    "Sentence Transformers. paraphrase-multilingual-MiniLM-L12-v2. https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "Hugging Face. Model card for distilbert-base-multilingual-cased. https://huggingface.co/distilbert/distilbert-base-multilingual-cased" ,
    "Arefyev, N.; Sheludko, B.; Podolskiy, A.; Panchenko, A. Always Keep Your Target in Mind: Studying Semantics and Improving Performance of Neural Lexical Substitution. COLING, 2020. https://aclanthology.org/2020.coling-main.107/",
    "Zhang, X.; Chen, Z.; Yu, Z. ProLex: A Benchmark for Language Proficiency-oriented Lexical Substitution. Findings of ACL, 2024. https://aclanthology.org/2024.findings-acl.502/",
    "Liu, H.; Henao, R. Learning to Substitute Words with Model-based Score Ranking. NAACL, 2025. https://aclanthology.org/2025.naacl-long.576/",
    "Sharipov, M.; Salaev, U. Uzbek affix finite state machine for stemming. arXiv, 2022. https://arxiv.org/abs/2205.10078",
    "Reimers, N.; Gurevych, I. Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. EMNLP-IJCNLP, 2019. https://aclanthology.org/D19-1410/",
    "Sanh, V.; Debut, L.; Chaumond, J.; Wolf, T. DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter. arXiv, 2019. https://arxiv.org/abs/1910.01108"
]
references.extend(study.REFERENCES)
for i, text in enumerate(references, 1):
    para(f"{i}. {text}", "8.1_references")


def insert_expanded_analysis():
    """Place each reviewed addition at the end of its corresponding section."""
    source = "\n".join((root / name).read_text(encoding="utf-8-sig")
                       for name in ("mdpi_expansion.md", "mdpi_supplement.md"))
    source = source.replace("@@ 3.1. Corpus", study.RELATED + "\n@@ 3.1. Corpus")
    block_table_count = 0
    paragraphs = doc.paragraphs
    for section in source.strip().split("@@ ")[1:]:
        anchor, content = section.split("\n", 1)
        index = next(i for i,p in enumerate(paragraphs) if p.text == anchor.strip())
        # The next numbered section at the same or a higher level ends this section.
        base_style = paragraphs[index].style.name
        target = next(p for p in paragraphs[index+1:]
                      if p.style.name == "MDPI_2.1_heading1"
                      or (base_style == "MDPI_2.2_heading2" and p.style.name == base_style))
        for chunk in content.strip().split("\n\n"):
            chunk = chunk.strip()
            if chunk.startswith("### "):
                level = "2.2_heading2" if re.match(r"^### (2\.\d+\.|5\.[34]\.|Appendix A\.)", chunk) else "2.3_heading3"
                element = para(chunk[4:],level)
                target._p.addprevious(element._p)
            elif chunk.startswith("|"):
                block_table_count += 1
                captions = [
                    "Table 1. Reverse finite-state suffix transitions.",
                    "Table 2. Training conditions for the two adaptation stages."
                ]
                cells = [[c.strip() for c in row.strip("|").split("|")] for row in chunk.splitlines()]
                widths = [2.2,4.25,3.55,3.1] if len(cells[0])==4 else [4.5,4.1,4.5]
                table(captions[block_table_count-1], cells[0], cells[2:], widths)
                target._p.addprevious(doc.paragraphs[-1]._p)
                target._p.addprevious(doc.tables[-1]._tbl)
            elif re.match(r"^1\. ",chunk):
                for step in chunk.splitlines():
                    p=para(step)
                    p.paragraph_format.space_after = Pt(4)
                    target._p.addprevious(p._p)
            else:
                element=para(chunk)
                target._p.addprevious(element._p)
    assert block_table_count==2
    diagnostics = read("mdpi_diagnostics")["groups"]
    destination = next(p for p in paragraphs if p.text.startswith("4.4. Lexical coverage"))
    labels = [
        ("Lookup: exact", "exact"), ("Lookup: finite-state", "fsm"),
        ("Candidate list: 2", "options 2"), ("Candidate list: 3", "options 3"),
        ("Candidate list: 4", "options 4"), ("Candidate list: 5", "options 5"),
        ("Candidate list: 6", "options 6"),
        ("Length: 9 to 16", "9–16"), ("Length: 17 to 24", "17–24"),
        ("Length: 25 or more", "25 or more")
    ]
    table("Table 6. Post-hoc recovery results. Totals are repeated across the three subgroup breakdowns.",
          ["Group", "n", "Stage 1", "Stage 2", "Gains", "Losses"],
          [(label, *diagnostics[key]) for label,key in labels],
          [4.9,1.4,1.8,1.8,1.6,1.6])
    destination._p.addprevious(doc.paragraphs[-1]._p)
    destination._p.addprevious(doc.tables[-1]._tbl)
    plot_subgroups(diagnostics)
    figure("mdpi_subgroups.png", "Figure 3. Net change in first-choice recovery by group. Each grouping covers all 1404 items.")
    for element in doc.paragraphs[-2:]:
        destination._p.addprevious(element._p)


def plot_subgroups(groups):
    keys = [["exact","fsm"],[f"options {i}" for i in range(2,7)],["9–16","17–24","25 or more"]]
    titles = ["A   Lookup route","B   Number of candidates","C   Sentence length"]
    names = [["Exact","Finite-state"],["2","3","4","5","6"],["9–16","17–24","25+"]]
    fig, axes = plt.subplots(1,3,figsize=(9,3.8),sharey=True,layout="constrained")
    for ax, subset, title, labels in zip(axes, keys, titles, names):
        values = [100*(groups[k][2]-groups[k][1])/groups[k][0] for k in subset]
        bars = ax.bar(labels,values,color=["#17677B" if v>=0 else "#94432D" for v in values],width=.63)
        ax.bar_label(bars, labels=[f"{v:+.1f}" for v in values],padding=3,fontsize=9)
        ax.axhline(0,color="#303030",lw=.7)
        ax.set_title(title,fontsize=10,loc="left")
        ax.set_ylim(-49,13)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Change in Top-1 (percentage points)")
    fig.savefig(root/"figures/mdpi_subgroups.png",dpi=250)
    plt.close(fig)


insert_expanded_analysis()

# Number references in order of first mention after the optional material is in place.
paragraphs=doc.paragraphs
end=next(i for i,p in enumerate(paragraphs) if p.text=="References")
order=[]
for p in paragraphs[:end]:
    for n in re.findall(r"\[(\d+)\]",p.text):
        if int(n) not in order:
            order.append(int(n))
assert sorted(order)==list(range(1,len(references)+1)), order
for p in paragraphs[:end]:
    for run in p.runs:
        if "[" in run.text:
            run.text=re.sub(r"\[(\d+)\]",lambda m: f"[{order.index(int(m[1]))+1}]",run.text)
for i,n in enumerate(order,1):
    p=paragraphs[end+i]
    p.text=f"{i}. "+references[n-1].replace("; ",", ")
    for run in p.runs:
        run.font.size=Pt(9)
    p.paragraph_format.keep_together=True
    p.paragraph_format.keep_with_next=False
for p in paragraphs[:end]:
    if "heading" in p.style.name:
        p.paragraph_format.keep_with_next=True
output = Path(sys.argv[1]) if len(sys.argv)>1 else root/"Maqola"/"Q1"/"Maqola_MDPI.docx"
output.parent.mkdir(parents=True,exist_ok=True)
doc.save(output)
assert zipfile.ZipFile(output).testzip() is None
reloaded = Document(output)
assert len(reloaded.tables) == 13 and len(reloaded.inline_shapes) == 4
saved_text = "\n".join(p.text for p in reloaded.paragraphs)
assert "DUNYO SPORT RIVOJLANISH DAVOM ETISH YO‘NALISHI" in saved_text and "15 accepted" in saved_text and "Repositories" not in saved_text
assert reloaded.paragraphs[1].style.name == "MDPI_1.2_title"
print(output, len(reloaded.paragraphs), len(reloaded.tables), len(reloaded.inline_shapes))
