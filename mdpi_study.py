"""Additional sections of the single MDPI article. All tables use measured runs."""
from docx.shared import Pt
import matplotlib.pyplot as plt
import numpy as np

TITLE = "Contextual Synonym Selection for Uzbek Gloss Retrieval with Dictionary-Constrained BERT Masking and Within-Family Ranking"
ABSTRACT = ("A word that fits an Uzbek sentence may change its meaning or lack an entry in a sign dictionary. "
"We trained multilingual BERT to mask dictionary spans and rank inflected alternatives from the same synonym family. "
"Three paired runs isolated the contribution of ranking from additional masked language modeling on 15,883 identical spans. "
"On 1548 additional Digitaluz sentences, ranking increased mean original-form recovery from 71.53% to 72.87% "
"(paired difference 1.34 percentage points, family-clustered 95% interval 0.21 to 2.50). "
"A local count model with unigram tie-breaking reached 76.81%. "
"With the original excluded, the joint models selected 15, 15 and 12 accepted substitutes in 18 exploratory cases. "
"On 456 further occurrences with independent corpus evidence, the ranking advantage was uncertain with two matching neighbors and absent with one-sided evidence. "
"Changing BERT weights alone left lexical coverage unchanged. Four project entries and contextual rules added 615 matched positions across 53,068 words. "
"These results separate the effects of candidate ranking, corpus frequency and dictionary support. The system retains unsupported forms for fingerspelling. "
"Evaluation of signed utterances requires independent judgments by signers.")

REFERENCES = [
    "Juraev, D.B., Ochilov, M.M., Abdullaeva, M.I. Semantically Enhanced Multimodal Neural Architecture for Uzbek Sign Language Translation. Adv. Comput. Int. J. 2025, 16, 9–27. https://doi.org/10.5121/acij.2025.16602",
    "Sharipov, M., Sobirov, O. Development of a Rule-Based Lemmatization Algorithm Through Finite State Machine for Uzbek Language. CEUR Workshop Proc. 2022, 3315. https://ceur-ws.org/Vol-3315/short01.pdf",
    "Joshi, M., Chen, D., Liu, Y., Weld, D.S., Zettlemoyer, L., Levy, O. SpanBERT. Improving Pre-training by Representing and Predicting Spans. Trans. Assoc. Comput. Linguist. 2020, 8, 64–77. https://doi.org/10.1162/tacl_a_00300",
    "Levine, Y., Lenz, B., Lieber, O., Abend, O., Leyton-Brown, K., Tennenholtz, M., Shoham, Y. PMI-Masking. Principled Masking of Correlated Spans. ICLR, 2021. https://openreview.net/forum?id=3Aoft6NWFej",
    "Amangeldy, N., Yerimbetova, A., Tursynova, N., Gazizova, N., Dospol, N., Orymbetov, A. Automatic transformation of Kazakh text into sign language glosses using multilingual transformer-based models. Front. Artif. Intell. 2026, 9, 1867966. https://doi.org/10.3389/frai.2026.1867966",
    "Müller, M., Jiang, Z., Moryossef, A., Rios, A., Ebling, S. Considerations for Meaningful Sign Language Machine Translation Based on Glosses. ACL, 2023, pp. 682–693. https://doi.org/10.18653/v1/2023.acl-short.60",
    "Guérin, H. The Uzbek Tense/Aspect/Modality System, p. 77. University of Chicago, CEERES. https://ceeres.uchicago.edu/resources/uzbek-tenseaspectmodality-system",
    "Vandewalle, J. On Uzbek Converb Constructions Expressing Motion Events. Bilig 2016, 78, 117–149. https://biblio.ugent.be/publication/6841908",
]

RELATED = """
### 2.6. Which part of the decision can training change?

Juraev, Ochilov and Abdullaeva [18] previously combined Uzbek n-gram processing, lemmatization, BERT candidate prediction, dictionary filtering and semantic reranking in a multimodal system. That precedent makes a narrower experiment especially useful. If gloss coverage rises after several components change, how much of the increase comes from learning a better ranker, and how much follows from authorizing additional forms? An experiment that changes the weights while holding the inventory fixed can answer the first part. A second pass with the same weights and an expanded inventory isolates the remaining change at the level of matched positions.

Finite-state analysis with a lemma lexicon has also been studied for Uzbek [19]. SpanBERT [20] masks contiguous spans and learns from span boundaries. PMI-Masking [21] uses co-occurrence to select correlated units. Our selection criterion is the availability of a dictionary analysis of a span. During the last adaptation step, the suffix path recovered on the observed word is transferred to its lexical alternatives. They compete in the same loss even when BERT assigns them different numbers of subword pieces. The ranking term tests whether the observed form can be separated from closely related candidates, a difficult case for an objective that scores only observed tokens.

Amangeldy et al. [22] train a Kazakh text-to-gloss model with aligned pairs. The present setting has a monolingual corpus and a sign dictionary. Without aligned sequences, word-level matches remain an intermediate representation. Müller et al. [23] discuss the limits of gloss-based evaluation. We accordingly measure how often a licensed label can be assigned and retain the source offsets that a reviewer needs to check a doubtful label. Neither overlap with the written input nor case formatting establishes that a signer would use that sequence.

Uzbek also illustrates a boundary problem. In the construction rivojlanib borish, the second verb contributes to the progression of an event [24]. Uzbek converb constructions can also express spatial movement [25]. A blanket substitution of davom etish for borish would erase that distinction. The project therefore allows the continuation reading only after an explicitly listed process form across a whitespace boundary. The label DAVOM ETISH conveys continuation and can lose some of the gradual aspect of the original.
"""


def methods(sub, para, read):
    train = read("lex_training_39")
    assert train['counts']=={'family':13385,'topic':2291,'process':207}
    assert train['steps']==662
    sub("3.5. A matched test of within-family ranking")
    para("The final stage asks whether BERT benefits from seeing the alternatives that the dictionary makes available at inference. All runs start from the same Stage 2 checkpoint. The training sampler scans the first 60 manifest entries using the original passage selection. It collects 13,385 synonym occurrences, 2291 topical spans and 207 expressions covering selected forms of rivojlanib bor- and davom et-. The topical filter includes sport, yo‘nalish, tendensiya and selected forms of rivojlan-. Counts describe spans, so one passage can contribute several observations. The worked example in Section 4.8 was excluded from this stage and the additional evaluation panel.")
    para("For each observed form y we construct C by applying its analyzed suffix sequence to the other members of its synonym group and including y itself. We retain the observed spelling for y and normalize candidate apostrophes for indexing. The candidate surface forms are hypothetical completions of the same hidden region. All positive contexts are Digitaluz passages. A topical span with no competing form has C = {y}. Unknown pieces, misaligned boundaries and sequences exceeding 128 positions are excluded at training time.")
    para("The encoder has 12 layers and 12 attention heads per layer. Each input position sums token, position and segment embeddings of width 768. The checkpoint supports 512 positions and a vocabulary of 119,547 pieces. The masked representation passes through a dense transformation, GELU and layer normalization before the vocabulary projection. For a candidate c of length m, x[c] denotes the sentence with m masks at the same source interval. The score and loss are")
    formulas = [
        ["s(c | x) = (1/m) ∑", "j = 1, …, m", " log p", "θ", "(c", "j", " | x[c])                  (1)"],
        ["L = −s(y | x) + λ [log ∑", "c ∈ C", " exp s(c | x) − s(y | x)]          (2)"],
    ]
    for formula in formulas:
        p=para("")
        p.paragraph_format.keep_with_next=True
        for j,part in enumerate(formula):
            run=p.add_run(part)
            run.font.name="Cambria Math"
            run.font.size=Pt(11)
            run.font.subscript=bool(j%2)
    para("Here θ denotes the trainable parameters and λ controls the ranking term. The first term averages the masked-token loss within each span. The second term compares complete candidates, assigning zero additional loss to a singleton. Candidates of equal length share one masked forward pass. A related word can be a legitimate substitute yet receive a lower training target because the writer used another form. The loss can therefore favor accurate reconstruction even when an alternative preserves meaning. We tested that prediction by separately withholding the original from the candidate set at evaluation.")
    para("For each of seeds 39, 40 and 41, we trained the same batches twice, once with λ = 0 and once with λ = 1. The control computes the same logits and multiplies the ranking term by zero. Each run used 662 AdamW updates, batches of at most 24 spans, a learning rate of 5 × 10⁻⁶ and the same trainable layers, clipping and precision as Stage 2. We retained the final checkpoint from every run. Seed 39 is the implementation default and illustrates paired item changes. All three seeds enter the matched comparison. They vary the final update sequence and dropout, with a shared earlier training history.")
    sub("3.6. Additional evaluation and controls for lexical frequency")
    para("We drew a second panel from the same six evaluation shards. The sampler inspected at most 20,000 documents per shard and admitted up to 400 per shard. Document identifiers and normalized sentence hashes excluded the 37,746 previous training and recovery items. We also filtered the development probe and the worked example. In manifest order the new counts were 400, 0, 348, 400, 0 and 400. The resulting 1548 items cover 90 target lemmas, with 1149 direct and 399 finite-state matches. The panel tests transfer to new documents within the corpus. Two shards contributed no additional eligible items.")
    para("The unigram control ranks by training frequency f(c). A second control ranks solely by G(c) from Section 3.3. The backoff control ranks by G(c) and uses f(c) to resolve ties, then retains the first alphabetically sorted candidate. Dictionary order in the 18-item probe follows the original file. Alphabetical order and dictionary order can therefore produce different baseline scores. All counts used to predict a choice come from the 36,342 training passages.")
    para("Micro agreement weights occurrences equally. Macro agreement averages the Top-1 rate within each target lemma, giving rare and common targets equal weight. We connected overlapping synonym lists into lexical families. To estimate the uncertainty of paired differences, we resampled the observed families with replacement 10,000 times using seed 37. For the matched ablation we averaged the paired indicator differences over the three seeds within each occurrence before resampling. The reported limits are the 2.5th and 97.5th percentiles of the resulting occurrence-weighted differences. This procedure conditions on the trained models. It does not resolve dependence among different expressions in the same source document.")
    sub("3.7. Evidence for alternatives in other documents")
    para("We removed the original form from the shortlist at each of 1839 synonym occurrences in the first panel. In 1496 cases we could reconstruct the original form from its lemma and retain at least two other single-word candidates. Requiring an adjacent word on both sides with whitespace separators left 1096 occurrences. We sought evidence in the first 10,000 characters of up to 20,000 documents from each held-out shard, excluding the document identifiers of both recovery panels. This left 65,030 evidence documents. The evidence search never contributes a count to the prediction models.")
    para("The strict test credits a candidate if the same left word, the inflected alternative and the same right word occur contiguously elsewhere. If none of the alternatives has a complete match, the secondary test accepts either adjacent pair. In each stratum we retain only targets for which some candidates have evidence and others do not. Of the 1096 targets, 427 lacked evidence, four had complete matches for every option and 209 had one-sided matches for every option. The remaining 57 and 399 occurrences form disjoint tests at the target level. Their source sentences come from the earlier panel, so they cannot be added to its sentence count.")
    para("A candidate can occur in a matching phrase and express the wrong sense. Conversely, a valid rare synonym can be missing from the search. We call this endpoint attestation agreement and report it apart from the 18 local acceptability lists. We compare the BERT score with either 0.30 G(c) added or twice the cosine between the source and candidate sentence embeddings added. Sentence similarity in this experiment uses the entire revised sentence. The deployed gloss lookup instead compares the lemma with cached headwords.")
    sub("3.8. Output constraints and reproducible checks")
    para("The original inventory contains 1362 normalized heads. The additional project inventory contributes DUNYO, RIVOJLANISH, DAVOM ETISH and YO‘NALISHI. Seven listed process forms can trigger the auxiliary rule, including rivojlanib, o‘sib and kengayib. Word boundaries, adjacency and the presence of the destination label in the inventory are checked before emission. A licensed mapping from tendensiya to yo‘nalish permits the possessive label where the affix sequence and inventory support it. This convention is specific to the project and has no independent status as a standardized sign dictionary.")
    para("We ran the full gloss pipeline on both panels under three conditions. The first used Stage 1 and the original inventory. The second changed the weights to the joint Stage 3 model. The third enabled the extra entries and contextual rules. For each source word we checked that the emitted label belonged to the active inventory or that the unrecognized word retained its full lowercase spelling. The output trace records source offsets, suffixes, lookup route and up to five ranked licensed candidates. A multiword head occupies one output slot. Coverage uses the number of input word positions aligned to that slot.")


def results(sub, para, table, read, root, figure):
    metrics=read("lex_eval8")
    alt=read("alternative8")
    ctrl=read("control_eval8")
    out=read("gloss_audit8")
    original, fresh=metrics["original"],metrics["fresh"]
    def model_row(name, label):
        a,b=[panel["models"][name] for panel in (original,fresh)]
        return (label,a["top1"],f"{100*a['macro']:.2f}",b["top1"],f"{100*b['macro']:.2f}",f"{b['mrr']:.3f}")
    sub("4.5. Frequency controls and transfer to additional documents")
    para("Counting neighboring words proved a strong control (Table 9). The original panel had 464 targets tied for the highest context score. Using unigram counts to break those ties increased correct choices among the tied targets from 168 to 299. This one change accounts for all 131 additional successes of backoff over context alone. Consequently, an improvement over a pretrained BERT score can coexist with a deficit against a much cheaper predictor.")
    table("Table 9. Whole-mask recovery. Top-1 columns are counts for 1404 and 1548 targets. Macro columns are percentages across 89 and 90 lemmas. MRR uses the additional panel.",
          ["Ranker","First","Macro","Added","Macro","MRR"],
          [model_row(k,v) for k,v in [("unigram","Unigram"),("context","Context G"),
           ("backoff","G + tie-break"),("stage1","Stage 1"),("stage2","Stage 2"),
           ("s39","Joint, seed 39"),("s40","Joint, seed 40"),("s41","Joint, seed 41"),
           ("s39_G","Joint 39 + 0.30 G")]], [3.7,1.7,2.05,1.9,2.05,1.7])
    para("Stage 2 raised the original occurrence-weighted result from 61.82% to 65.74%. Giving each lemma equal weight changed the direction of the difference, from 43.92% to 42.93%. The paired macro difference was −1.00 points, with a lemma-resampled interval from −5.01 to 2.66. In 1069 items whose target lemma appeared at least 101 times as a surface word during training, the count increased from 690 to 756. In the other 335 items it fell from 178 to 167. Removing the ten most frequent test lemmas left only four additional successes in 705 items. The aggregate gain is therefore concentrated in frequent forms.")
    para("On additional documents the joint checkpoint with seed 39 improved from 960 to 1135 correct decisions relative to Stage 2. It corrected 243 choices and lost 68. The paired difference of 11.30 percentage points had a family-resampled interval of 7.28 to 16.33. Against backoff the same checkpoint gained 132 and lost 186, a difference of −3.49 points with limits of −6.95 and −0.49. Adding 0.30 G(c) raised its count to 1146. The larger gain over Stage 2 includes the effects of continued training, target selection and the ranking loss.")
    para("The tokenizer returned an unknown piece in at least one candidate for one row of each recovery panel. The main analysis keeps the historical scoring convention and scores the corresponding vocabulary ID. Excluding these rows left 1076 of 1403 and 1135 of 1547 correct for the default checkpoint. No affected options occurred in the alternative-only tests. The interactive system discards unknown-piece candidates before emitting a synonym.")
    sub("4.6. What does the ranking objective add?")
    para("Table 10 compares final-stage runs with the same spans, order, initial weights, trainable layers and update budget. The gain attributable to the ranking term was smaller than the comparison with Stage 2 suggests. Figure 4 shows paired results from individual seeds. On the additional panel every seed improved relative to its corresponding control.")
    names=[("original","Recovery A"),("fresh","Recovery B"),("trigram","Two neighbors"),
           ("bigram","Either neighbor"),("probe","Local probe")]
    def ablate(key,label):
        r=ctrl[key]
        n=r["39"]["n"]
        ci="—" if "ci95" not in r else " to ".join(f"{100*x:.2f}" for x in r["ci95"])
        pair=lambda x:f"{100*r[x+'_mean']:.2f} ± {100*r[x+'_sd']:.2f}"
        delta=r["delta"] if abs(r["delta"])>1e-7 else 0.
        return (label,n,pair("control"),pair("joint"),f"{100*delta:+.2f}",ci)
    table("Table 10. Paired final-stage ablation. Means and sample standard deviations are percentages over three seeds. Differences and family bootstrap limits are in percentage points.",
          ["Endpoint","n","MLM only","Joint","Δ","95% interval"],[ablate(k,v) for k,v in names],
          [3.05,1.15,2.55,2.55,1.3,2.55])
    fig,axes=plt.subplots(1,4,figsize=(9.1,3.9),layout="constrained")
    for ax,(k,v) in zip(axes,names[:4]):
        r=ctrl[k]
        other=metrics.get(k) or alt[k]
        for i,color in zip((39,40,41),("#146457","#B24B25","#415894")):
            z=[r[str(i)]["top1"],other["models"][f"s{i}"]["top1"]]
            ax.plot([0,1],np.array(z)*100/r[str(i)]["n"],"o-",color=color,lw=1.8,ms=5,label=str(i))
        ax.set(xlim=(-.18,1.18),ylim=(66,86),xticks=[0,1],xticklabels=["MLM","Joint"])
        ax.set_title(v,loc="left",fontsize=10)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",color="#e5e5e5",lw=.6)
    axes[0].set_ylabel("First-choice agreement (%)")
    axes[0].legend(ncol=3,fontsize=7,handlelength=1,columnspacing=.65,handletextpad=.3,loc="upper center",frameon=False)
    fig.savefig(root/"figures/mdpi_paired.png",dpi=260)
    plt.close(fig)
    figure("mdpi_paired.png","Figure 4. Matched training runs. Lines join the same seed across objectives. A and B denote the original and additional panels. The last two panels score corpus evidence after removing the source word.")
    para("Additional MLM training alone reached 1114, 1102 and 1106 correct recoveries on panel B. The corresponding joint runs reached 1135, 1126 and 1123. Averaging their paired differences yielded 1.34 percentage points. In the one-sided evidence stratum, the joint and control models each obtained 960 hits summed over three runs of 399 choices. The zero average difference conceals gains and losses across seeds. The 57 strict cases gave a positive point estimate with an interval spanning zero. Those strata provide little support for extrapolating the improvement in recovery to synonym quality.")
    sub("4.7. Selecting a different word and the role of SBERT")
    para("The strongest local predictor depended on the definition of success (Table 11). A complete three-word match rewarded the context-only model, which found 52 supported alternatives in 57 cases. When only adjacent pairs were available, unigram frequency alone reached 330 of 399. Because the reference itself depends on local occurrence, frequent forms have more opportunities to receive credit. The uniform-choice expectations are 48.25% and 50.67%, calculated separately for each shortlist and averaged over targets.")
    def ar(k,label):
        vals=[alt[x]["models"][k] for x in ("trigram","bigram","probe")]
        return (label,*[x["top1"] for x in vals],alt["probe"]["choice_rows"][k],f"{vals[-1]['mrr']:.3f}")
    table("Table 11. Original-excluded Top-1 counts. The last two count columns use local references. The 12-item column excludes lists in which every candidate receives credit. MRR uses all 18.",
         ["Ranker","Both /57","Either /399","All /18","Subset /12","MRR"],
         [ar(k,v) for k,v in [("alphabetical","Alphabetical"),("unigram","Unigram"),("context","Context G"),
          ("backoff","G + tie-break"),("stage2","Stage 2"),("sbert","SBERT"),
          ("s39","Joint 39"),("s40","Joint 40"),("s41","Joint 41"),
          ("s39_G","Joint 39 + G"),("s39_sem","Joint 39 + SBERT")]],
         [3.9,1.85,2.25,1.75,1.85,1.6])
    para("For seed 39, adding sentence similarity changed agreement from 44 to 45 out of 57 and from 317 to 319 out of 399. The other two seeds showed no change in aggregate counts on either stratum. On the 18-item probe the combined score gave 15, 15 and 12 hits, identical in total to the corresponding runs without sentence similarity. The extra encoder had a small and inconsistent effect on these endpoints. The experiment does not isolate the value of the gloss headword index for retrieval speed.")
    para("Six local lists accepted every available alternative. Of the other 12 cases, the default model, sequential Stage 1 scorer and dictionary file order each received credit in nine. Pure sentence cosine received credit in eight. In this small sample the ordering of entries already predicts several of the local reference choices. These examples are useful for inspecting decisions and too few for a claim about general semantic accuracy.")
    sub("4.8. What changes the gloss output?")
    para("Table 12 counts source word positions after the whole pipeline, including dictionary-authorized synonyms. It therefore includes more matches than direct dictionary lookup in Table 7. Replacing the weights made no change to the binary coverage of any position in either panel. A ranker can change the identity of a winning candidate without changing whether a label is emitted. Adding the four project entries and their rules covered 284 more positions on panel A and 331 more on panel B. No previously matched position lost coverage.")
    def coverage(panel,stage,label):
        v=out[stage][panel]
        r=v["routes"]
        return (label,v["words"],r["exact"]+r["fsm"],r["synonym"],r.get("converb",0)+r.get("continuation",0),
                r["fingerspell"],f"{100*v['matched']/v['words']:.2f}")
    table("Table 12. Coverage by source word. Direct combines exact and finite-state matches. Rules combine converb and auxiliary mapping. Spell counts preserved lowercase forms.",
          ["Panel / model","Words","Direct","Syn.","Rules","Spell","%"],
          [coverage(p,k,prefix+v) for p,prefix in [("original","A / "),("fresh","B / ")]
           for k,v in [("legacy","Stage 1"),("trained","Joint"),("project","Joint + rules")]],
          [3.45,1.75,1.75,1.25,1.4,1.85,1.7])
    project,distil=read("bench_project"),read("bench_project_distil")
    para(f"A second CPU timing session used the updated inventory for both configurations and the same two-thread procedure as Table 8. The joint model reached {project['correct']}/18 with a median scoring time of {project['median']:.1f} ms and P95 of {project['p95']:.1f} ms. DistilBERT reached {distil['correct']}/18 in {distil['median']:.1f} ms at the median and {distil['p95']:.1f} ms at P95. Resident memory after gloss processing was {project['glossrss']:.0f} and {distil['glossrss']:.0f} MiB, respectively. Each mode emitted two synonym replacements over the 18 inputs. Latency estimates from different sessions can vary with other host activity. These measurements describe one desktop CPU.")
    assert out["full"]==out["light"]
    para("The worked example is a project acceptance check. It was used to define the output convention, so it cannot validate the model independently. For Dunyo sportining rivojlanib borish tendensiyasida, both inference modes returned the same five aligned entries shown in Table 13.")
    p=para(out["full"]["output"])
    p.runs[0].bold=True
    table("Table 13. Alignment of the worked example. A multiword gloss occupies one slot.",
          ["Input","Analysis","Output","Reason"],
          [("Dunyo","dunyo","DUNYO","Project head"),
           ("sportining","sport + i + ning","SPORT","Base inventory"),
           ("rivojlanib","rivojlan- + ib","RIVOJLANISH","Listed converb"),
           ("borish","after rivojlanib","DAVOM ETISH","Continuation"),
           ("tendensiyasida","tendensiya + si + da","YO‘NALISHI","Licensed equivalent")],
          [3.05,3.65,3.35,3.3])
    para("The last substitution has a single eligible target. The scorer checks that its masked pieces are usable, and the possessive rule preserves the project label. No competition between several alternatives occurs at that position. The same auxiliary rule stays inactive after a destination or across punctuation. If eligibility fails, the output retains the original surface form in lowercase, including its inflections. This behavior makes missing lexicon coverage visible to the spelling module.")
