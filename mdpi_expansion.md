@@ 1.1. Substitution in Uzbek text
### 1.1.1. The decision addressed by lexical substitution

A dictionary supplies possibilities at the level of entries. A reader interprets a word at the level of a sentence. The difference matters when two entries share a general meaning but differ in the kinds of nouns they modify, the strength of the evaluation they express, or the kind of event they describe. A method that lists every related word may therefore be useful for browsing and poor at choosing a replacement. We study the decision at a specified span and keep the other written words fixed. The unit of evaluation is an occurrence, not an entry in isolation.

We distinguish acceptability along three axes. The first is referential continuity, which requires keeping the relevant event or entity. The second is grammatical compatibility with the surrounding words, including case and agreement. The third is the natural use of the candidate in that particular expression. A fluent sentence can fail the first criterion. A faithful replacement can fail the second if the required suffix is missing. Likewise, a dictionary synonym may retain broad meaning while producing a collocation that an Uzbek speaker would hesitate to use. The experiment uses lists of accepted alternatives as an operational label for these properties. Their individual contributions were not annotated.

The engineering task starts with the user's text and a selected occurrence. The synonym inventory supplies alternatives, the contextual scorer ranks them, and the replacement operation returns a revised sentence. A second path maps surface spans to lexical glosses associated with a sign dictionary. The gloss path exposes unsupported units for fingerspelling. It does not assess signer preferences, sign order, or discourse structure. These are separate responsibilities of an integrated translation system.

@@ 2. Related Work
### 2.1. From lexical resources to contextual candidate selection

The English SemEval task framed substitution as choosing replacements for a target in context [1]. This formulation is more useful here than testing whether a word vector puts synonyms close together. An evaluator can give credit to several replacements even when they would not be equivalent in every situation. It also makes the evaluation dependent on the coverage and consistency of reference judgments. Our substitution probe follows the occurrence-based formulation, although it is much smaller and the alternatives are limited to the local dictionary.

Zhou et al. [3] used BERT to address both the discovery of candidates and the effect of a replacement on the whole sentence. The distinction between the two stages is consequential for this study. Predicting arbitrary items at a masked position gives access to vocabulary beyond a dictionary, but plausible predictions can be different from the meaning of the original. Restricting the shortlist improves control and makes errors easier to trace to the inventory or scorer. In return, a suitable form outside the list is unreachable. The present study measures changes in the ranking of shared candidates.

Arefyev et al. [12] studied how information about the target can be retained when generating lexical substitutes. This highlights a limitation of deleting the target from the model input. Context on its own may identify several plausible ways to continue the sentence without identifying the meaning the author intended. In our system the target is retained indirectly, through the lexical family. In the recovery benchmark the family includes the original surface form. In substitution the original is excluded, while the family still limits which alternatives are admissible. These design decisions explain why the larger benchmark has a different interpretation from a generation benchmark.

SWORDS evaluates proposed words by collecting human judgments on their contextual acceptability [8]. This design helps where an annotator is likely to overlook an alternative when asked to produce one unaided. ProLex [13] adds a distinct objective, replacing vocabulary with alternatives appropriate for a language proficiency level. Liu and Henao [14] use a sentence-level model score to inform the training and evaluation of substitution. Together these studies illustrate that a system's preferred answer depends on how acceptability is defined. Our experiment has an ungraded set of local answers. It cannot distinguish an equally good alternative from a preferable editorial choice when both appear in the list.

### 2.2. Masked scoring and the unit of normalization

BERT predicts masked tokens after incorporating context from both sides of the sentence [2]. Salazar et al. [4] scored strings by masking tokens one at a time. That approach is pertinent when an Uzbek candidate is split into several WordPieces. Evaluating only the first piece can miss the lexical or morphological contribution of the rest. Averaging the log scores reduces the tendency of a sum of negative terms to penalize length automatically. A score can still depend on the tokenizer and on how many visible pieces identify the hidden piece.

In contrast, simultaneous masking makes every piece of a span unavailable to every other predicted position. The output positions share a contextual encoding, but the probabilities used by our scorer remain conditional marginals at the individual positions. Selecting a candidate by their average does not explicitly model the joint probability of the resulting expression. The open prediction benchmark is stricter than the candidate ranker because the output at every position must match the source exactly. The two evaluations expose different aspects of the same masked language model.

The practical question is whether a chosen training policy aligns with the inference task. Increasing the ability to recover a dictionary span from a blank can improve reconstruction without improving the semantic relation between the input and a proposed replacement. The second stage in this study exposes the model to whole masks, while the sequential scorer is evaluated separately. Both stages use the same architecture, facilitating the comparison of masking policies at the saved-checkpoint level.

### 2.3. Uzbek morphology, dictionaries, and gloss processing

UZWORDNET organizes lexical senses and links them in a form compatible with WordNet-style applications [5]. SimRelUz collects judgments of relatedness and similarity for Uzbek word pairs and makes the distinction between topical association and near-equivalence explicit [6]. UzBERT investigates language-specific masked pretraining [7]. These resources address different problems. A sense inventory can improve candidate recall, pair judgments can constrain the use of embeddings, and monolingual weights can change how Uzbek expressions are encoded. The experiments here used local dictionaries and multilingual BERT, so none of these external resources contributes directly to the reported numeric scores.

Sharipov and Salaev describe an Uzbek finite-state approach to affix stripping [15]. A finite-state representation is attractive because the sequences and ordering of accepted endings can be written explicitly and inspected on a single word. A rule that strips a suffix also needs evidence that the remaining material is an acceptable base. Our implementation combines such validation with exact dictionary lookup and phrase matching. It covers only a restricted set of nominal and verbal endings. The purpose is to recognize more plausible dictionary keys, while the token trace makes it possible to audit over-stripping afterward.

For gloss lookup, a multiword unit presents an additional boundary decision. Even if its constituents have independent entries, the phrase may have a conventional label that is preferred as a unit. Conversely, matching a local phrase does not guarantee that its senses are appropriate in a different sentence. The use of character offsets allows the application to keep a clear correspondence between an input span and the proposed gloss. This makes the output easier to review or pass to a separate signing module.

### 2.4. Dense retrieval and execution cost

Sentence-BERT supports comparison of independently encoded strings using vector similarity [16]. This allows us to store the gloss lexicon as a matrix of normalized embeddings and reuse it. The current system encodes an unmatched lemma as a query. A gloss can move up the ranked list because of distributional association, transliteration, or topical similarity. Eligibility is therefore checked against the dictionary intersection before cosine similarity can change the emitted text. This policy uses dense retrieval to rank a permitted set rather than to certify synonymy.

Sanh et al. introduced DistilBERT as a model compression approach [17]. The evaluation in this study uses the released multilingual distilled checkpoint. The comparison targets practical differences in CPU timing and process memory with the local implementation. It does not control adaptation history or establish the best architectural choice for every device. In particular, the full gloss path also uses a sentence encoder, so its latency includes work that the lightweight mode omits.

### 2.5. Relationship to existing work

The contribution is a controlled comparison of dictionary-constrained Uzbek MLM pipelines on the same corpus-derived inputs, with explicit transitions from word boundaries to subword masks and from surface forms to a gloss dictionary. The study brings together several established techniques. The evidence is at the level of an empirical system and its component measurements. It does not claim a new Transformer architecture, a comprehensive grammatical analyser, or an end-to-end sign translation benchmark. The evaluation records identify which claims can be made about recovery, substitution, lexical coverage, and execution cost independently.

@@ 3.1. Corpus and evaluation partitions
### 3.1.1. Manifest, storage and sampling audit

The manifest is the unit of provenance for the corpus. An entry specifies the remote path, the expected file length, and the SHA-256 digest. The revision identifies the snapshot from which each compressed shard is retrieved. Re-running the acquisition script reuses a verified file already present at the destination and resumes incomplete downloads where supported. A successful download does not alter the choice of training and evaluation shards. Keeping revision and path in the manifest also prevents a test corpus silently changing when a later version of Digitaluz is released.

The experiment retains the original Parquet files and reads only the identifier and text columns needed to construct the sample. Normalizing a token sequence for duplicate detection or updating a count table does not require writing a second text dataset. Sampled passages are temporarily held in memory for shuffling and batching. The n-gram counters are persisted separately, along with trained weights and evaluation metadata. This design saves disk space at the cost of re-reading the source files when rebuilding the sample. The compressed source size and the number of passages supplied to the optimizer are both reported so they can be interpreted correctly.

The split is by manifest entry. This prevents the ordinary case of selecting distinct passages from one document and placing them in different splits. However, documents can share republications and repeated terms across shards. An exact digest comparison was used to suppress normalized duplicate fragments. The held-out records are identified by both document ID and a digest of the selected fragment. A document ID alone does not uniquely identify a segment after punctuation-based splitting. Re-extracting the fragment and verifying its digest establishes that evaluations use the intended text. Checkpoint digests serve a parallel purpose for weights.

The sampler uses eligible early fragments and caps the number from each shard. Consequently, a larger file does not necessarily contribute proportionally more passages. The filter on the number of alphabetic tokens favors prose-like regions. Requiring a lexical match for recovery favors items whose target family is represented in the dictionary. This keeps the ranking problem well defined and limits generalizability. Repeated boilerplate, domain composition, rare terms, and near-duplicates would require a separate corpus audit. The published split makes those follow-up checks possible without making the corpus redundant on disk.

### 3.1.2. What was shared across the experiments

The large recovery task uses the first eligible lexical occurrence in each retained evaluation fragment. Its options contain the attested word and reformattings of related dictionary entries. Controlling the candidates across models means that a higher score can be attributed to ranking rather than to offering a larger vocabulary in one condition. Because the original is eligible, this experiment measures how well the model prefers an observed surface form over alternatives given the lexical family. It is not an unconstrained test in which the model must discover the missing family on its own.

The substitution probe instead excludes the marked form and grants credit for reaching any of the locally accepted replacements. Each answer applies to a particular sentence and target position. The source sentences are corpus text, while acceptability judgments are locally compiled. The probe has been reused in development, so its value is primarily diagnostic. It is possible for two rankers to obtain the same total by succeeding on different examples. Until a larger blind test is added, fine distinctions between those rankers should be treated with care.

The phrase reconstruction experiment evaluates a selected multiword span, stripping its visible text from the model input and requiring exact recovery of the source WordPieces. Generic alternatives that preserve the idea receive no credit in that experiment. The gloss coverage experiment counts matched word positions, whether matched by exact lookup or supported morphology. It takes the original sequence as input and does not use sentence-level judgments of gloss correctness. These distinctions define the denominators that appear throughout the manuscript.

@@ 3.2. Dictionary n-grams and the reverse finite-state analyser
### 3.2.1. Algorithm 1. Longest dictionary match

The input is a Unicode string. A word pattern extracts visible spans and carries forward the original start and end offsets. Apostrophes are normalized for indexing and letters are made lowercase for matching. The surface string is preserved in the output record. This dual representation permits the same key to be recognized in different typographic forms without replacing punctuation or changing positions in the original string.

1. Prepare sets of normalized synonym and gloss keys. For a multiword gloss key, preserve its sequence of component words.
2. Starting at the first remaining word position, generate windows from the maximum length supported by the dictionary down to one.
3. Reject a window if any internal gap is not whitespace. Query the dictionary for the full normalized window.
4. For a window without an exact match, enumerate admissible analyses of its component forms. Accept only a resulting sequence that is a complete dictionary key.
5. Return the first accepted window with its offsets and route. If none is accepted, emit the original single token as unmatched. Advance by the length of the emitted unit and repeat.

One consequence is that a longer morphology-supported window can take priority over a shorter exact window. This is useful if the inflected ending belongs to a component of an established expression. It can be a source of error if the longer expression is present in the inventory but its sense is inappropriate. The code reports the route so cases of this kind can be inspected. The pivot from punctuation to a whitespace test also keeps the scanner from combining words that fall on opposite sides of a comma.

An exact-window implementation makes at most nL dictionary queries for n detected words and maximum window length L. Building each key from its components costs up to L operations, and the finite-state product can cost more when several analyses survive for each component. The width is bounded by five in the current sign lexicon. To reduce repeated work, word-level analyses are cached and only dictionary-supported components enter the Cartesian product. This keeps the procedure small while leaving open the option of a trie or a compiled transducer for a much larger dictionary.

### 3.2.2. Algorithm 2. Reverse suffix analysis and validation

The transition system starts at the right edge because outer inflections are encountered first when scanning from the end. The nominal path may peel case, then possession, then plural. Some correctly formed words contain only one or two of these layers. The verbal path instead handles selected tense or person endings, with an optional negative marker on a selected path. The analyzer attaches -moq when converting a recognized verbal stem into the dictionary's infinitive form. Every tentative output must still be supported by the dictionary.

| State reached | Role in the analysis | Representative endings | Next possible state |
|---|---|---|---|
| 0 | Start at the right edge | None | 1, 2, 3, 4, 5 |
| 1 | Case ending removed | -ning, -dan, -ga | 2 or 3 |
| 2 | Possessive ending removed | -im, -ingiz, -si | 3 |
| 3 | Plural ending removed | -lar | Stop |
| 4 | Selected person ending removed | -man, -san, -siz | 5 |
| 5 | Selected verbal ending removed | -di, -gan, -moqda | 6 |
| 6 | Negation removed | -ma | Stop |

For example, yordamlarimizdan can be examined in the order -dan, -imiz, -lar. The remaining form yordam is then checked. The stored suffix chain is written in the forward sequence, lar + imiz + dan, which makes it available for inspection and limited reconstruction. The example illustrates an allowed transition sequence. It is not a participant in the corpus-based evaluation.

An unconditional suffix remover could strip a word that happens to end in the same letters. The exact key test protects known surface sequences and the lexical validation rejects many accidental stems. The implementation also checks selected dative and possessive allomorphs. For candidate restoration, it chooses the dative variant by the new stem ending and adapts selected possessive endings according to the final vowel. This is a limited procedure. Stem alternations, derived nouns, properly analyzing ambiguous homographs, and context-dependent selection among analyses remain candidate sources of error.

### 3.2.3. Output representation and traceability

For each detected unit the trace includes the character span, the original text, the normalized key or lemma, the stripped suffixes, and the route used to obtain a gloss. A successful substitution can therefore be inspected at the exact place where it occurs. The source form is retained even when the gloss loses the surface endings. This makes the transformation reversible at the record level and allows a later component to render the surface form when it needs spelling or richer morphological information.

Coverage is calculated over word positions, so a phrase of length three covers three positions. The match also counts as one multiword event. Both figures are useful. In a system that recognizes one long entry in place of several short entries, the number of lexical records may decrease even though the number of positions covered rises. Keeping the units explicit makes the coverage comparison informative when lookup strategies segment sentences differently.

@@ 3.3. BERT MLM training and candidate scoring
### 3.3.1. Training schedule and objective

The initial model is multilingual cased BERT with its existing vocabulary and MLM head. The adaptation modifies a subset of the parameters. Freezing earlier layers leaves their representations available, while updating the last four encoder blocks and the prediction transformation allows the distribution at masked positions to move toward Digitaluz text. The limited schedule also reduces the cost of each update compared with training the full network. It leaves a single random seed and training budget as limitations of the empirical design.

Under the first masking schedule, positions are chosen individually. The masked tensor, attention mask, and original labels are constructed from the same batch. The loss is the average negative log probability of the original tokens at selected positions. Positions outside the mask carry context but have no direct contribution to that loss. Original token identity is essential to constructing the labels in the recovery objective. It does not mean that identifying a synonym was part of the optimization target.

The second schedule begins from the first trained checkpoint. A longest-match scanner identifies eligible dictionary spans. We choose a multiword span if the fragment contains one, otherwise another known span may be chosen. The masking operation aligns the character interval with the original WordPiece offsets. Every overlapping piece must fall within the retained sequence. This criterion prevents a truncated tail from being treated as a recoverable label for the full phrase. The training loss then covers all pieces in the selected span.

| Setting | Stage 1 | Stage 2 |
|---|---|---|
| Starting weights | mBERT base | Saved Stage 1 |
| Mask selection | Individual eligible IDs | All pieces of one dictionary span |
| Training units | 36,342 passages | 35,085 masked spans |
| Optimizer updates | 1136 | 1097 |
| Maximum sequence length | 96 WordPieces | 128 WordPieces |
| Learning rate | 0.00001 | 0.000005 |
| Seed | 37 | 38 |

The training curves contain batch-level cross-entropy values and a moving average intended to show the broad behavior of each run. Different masks make the two curves unsuitable as direct measures of comparative prediction quality. The selected checkpoints were saved at the end of each schedule and reloaded for the reported evaluations. This reduces the risk of inadvertently mixing results from a training process with weights from a different checkpoint. It does not establish that the final update is an optimal stopping point.

### 3.3.2. Algorithm 3. Candidate placement and token masking

Let text X contain a target interval from a to b. For a candidate c, form a new sentence by retaining the prefix before a and suffix starting at b and inserting c in between. The end of the replacement interval is a plus the character length of c. Tokenize this sentence and retain an offset interval for each token. Mark a token when its offset overlaps the replacement. The list of marked positions is now the precise span to be scored. This is how the word-level dictionary decision connects to the fixed model vocabulary.

1. Construct the candidate sentence X(c).
2. Locate the candidate WordPieces by their character offsets. Keep their original IDs as the labels.
3. In sequential mode, score each marked position in a separate masked input. In simultaneous mode, replace the IDs at all marked positions at once.
4. Read the log probability of each saved ID at its corresponding position. Average the resulting values within the candidate.
5. Rank the eligible candidates in descending order of that mean. Return the candidate, the revised sentence, and its score.

Length normalization allows candidates with different WordPiece counts to be compared on a common scale. It does not remove segmentation effects. A candidate split into two predictable pieces may receive a different score from one represented by an uncommon single token. Likewise the sequential policy can use within-word evidence that is unavailable under simultaneous masking. In practice the two policies provide distinct views of candidate fit.

For identical masked inputs, an inference pass can be reused across candidates. The contextual encoder sees the same visible sequence and mask IDs, while the scorer selects different target IDs from the resulting distributions. Reuse requires identical masked token IDs and assumes that the remaining input tensors are equivalent for the current single-sentence tokenizer. The whole-mask scorer limits itself to the local left and right context around the span. The batched checkpoint validation uses the retained evaluation sentence. These inputs are short, but the distinction should be considered for longer user text.

### 3.3.3. Statistical context and score fusion

Dictionary n-grams are the windows used to locate known units. Statistical n-grams instead count observed token sequences in the selected training passages. For a candidate c at a marked word position we consult the frequency of the left bigram, right bigram, and centered trigram. Each count is converted using log(1 + count) so a very frequent phrase does not dominate in direct proportion to raw frequency. The trigram receives half the weight and the bigrams share the remainder. Missing patterns contribute zero.

A weighted sum combines this count signal with the masked score. The same coefficients are applied to every eligible item without tuning them against the 1404 test outcomes. The surface version keeps the observed words. The normalized version reduces selected affixed forms on the training side and uses the lexical analyser on the scoring side. Because these two procedures are not identical, the normalization comparison includes an implementation mismatch. A clean future ablation would hold the normalization algorithm fixed across sides and use a separate development partition to choose weights.

A surface count rewards patterns that already occur with the candidate. This is relevant to recovery, where the observed word is admissible and a familiar neighboring pattern can act as a prior. In substitution, however, the desired word may simply be a rarer and equally good alternative. The two tasks can therefore respond differently to the same weight. Reporting both in the same article makes this distinction visible.

@@ 3.4. Embedding retrieval, gloss output and timing
### 3.4.1. Algorithm 4. Cached gloss search and dictionary-licensed fallback

The gloss dictionary is represented by the sequence of normalized allowed keys and an embedding matrix whose rows have the same order. The encoder maps each string to contextual token outputs. Mean pooling excludes positions that correspond to padding. A final normalization scales the vector to unit length. For normalized vectors the dot product equals cosine similarity, so all heads can be compared with one matrix multiplication. A cache key derived from the normalized vocabulary and the encoder identifier and revision ensures that changed entries trigger re-encoding.

1. Read the scanned span, its lemma, and the recorded suffix chain.
2. If the lemma has an exact gloss head, emit that head in uppercase.
3. Otherwise, intersect the synonym entries for the lemma with the allowed gloss heads.
4. For licensed alternatives, combine the whole-mask MLM score and twice the embedding cosine score. Apply the configured threshold when more than one licensed entry competes.
5. If no licensed option qualifies, emit the original form in lowercase. Preserve any unverified embedding neighbors only in the diagnostic trace.

The threshold in the full mode is a fixed heuristic. It does not represent a calibrated probability that the sequence is grammatical or that meaning is preserved. A single licensed candidate is treated as a direct dictionary bridge, subject to a finite MLM score. In light mode the sentence embedding model is omitted and the licensed candidates are ordered using DistilBERT. In both modes the unsupported word retains its suffixes. This follows the convention used by the downstream spelling interface.

An embedding index is especially helpful when the same lexicon is reused across requests. Its memory requirement is proportional to the number of entries and the embedding width. It adds some cost at loading time but removes the need to re-encode every lexicon entry for each incoming sentence. The full path still encodes lookup queries. Timing the whole application therefore captures more than the MLM forward pass, and the two costs should be reported with different labels.

### 3.4.2. Timing scope and hardware interpretation

We preloaded each model in its own process and allowed a warm-up pass. The timed interval for scoring begins before candidate scoring, so it includes tokenization and framework overhead. For 54 measured observations, the 52nd ordered latency is an empirical estimate close to the 95th percentile. It is descriptive for this small repeated workload. Variation in how many candidates have different lengths, operating system scheduling, and shared host activity can affect this upper-tail measurement.

The process RSS includes libraries and runtime state as well as model weights. It depends on input sequence length, caching, and the memory allocator. Tensor size therefore cannot be inferred by subtracting a fixed constant from RSS. The comparisons are relevant to choosing between the measured Windows CPU configurations. They should not be quoted as latency on a phone, an embedded processor, or a production server under concurrent request load.

In the end-to-end measurement, many tokens resolve through direct dictionary lookup or leave through the lowercase fallback without MLM candidate scoring. The workload therefore determines whether the simplified configuration offers a small or large benefit. A benchmark for a specific device should control candidate counts and the fraction of queries requiring the model, repeat both cold-start and warm tests, and record the hardware and thread limit.

@@ 4.1. Recovery with sequential masking
### 4.1.1. Reading the recovery comparisons

The base BERT condition answers how well the initial model recognizes the original within the lexically supplied family. Holding the original and alternatives fixed lets us compare it to adaptation without a change in recall attributable to candidate search. The improvement from 837 to 880 concerns the first rank. It is smaller than the improvement after adding the observed surface context, where 931 items reach first place. A difference of 51 between the two adapted configurations should be read as a difference between totals unless the individual transition records for those configurations are available.

Top-3 changes little for three reasons. The candidate set is small, the attested target is placed in it by construction, and reasonably competitive rankers rarely put the target very low. In such conditions a higher MRR can reflect a substantial reshuffling of the upper ranks without changing whether the answer appears in the first three. MRR provides a smooth rank summary, while Top-1 has a direct interpretation for a system that automatically selects a single output. Reporting both avoids treating a saturated measure as evidence of a uniformly strong ranking.

The observed advantage of surface over normalized counts is three cases in 1404 evaluations. The difference is small relative to the size of the test and the larger gain from adding either count feature to the adapted model. Several mechanisms can produce this pattern. Surface form may retain possessive or case information that helps disambiguate the context. On the other hand, normalization can improve coverage for an inflected form that does not recur exactly. Since the training and scoring normalization implementations differ, the aggregate result cannot tell which explanation applies in particular cases. A direct audit would retain the differing rank records and attach the lexical analysis to each changed item.

@@ 4.2. Substitution on naturally occurring text
### 4.2.1. Qualitative interpretation and reference coverage

The example dunyo rekordlari illustrates a useful decision that a dictionary can leave unresolved. Both olam and jahon are related to dunyo. The noun rekordlari restricts the natural combination. The phrase jahon rekordlari is accordingly a valuable contextual choice. A benchmark for contextual discrimination should include items where two occurrences of the same source word license different replacements. That design tests whether the model responds to meaning or repeats a preference associated with the target family.

Examples where both systems have an accepted answer are less informative about contextual discrimination. If every listed option is acceptable, switching the order has no effect on accuracy. If only one option exists, ranking cannot improve the result. For that reason, showing the number and composition of candidates alongside a substitution accuracy is desirable. The existing 18-item probe does not provide independent labels for every proposed alternative, so the error analysis uses only the supplied acceptable sets.

A model may also disagree with the reference for a reasonable editorial reason. Consider a replacement that retains the event but strengthens its intensity, as in some choices between katta and ulkan. Some readers will accept it and others will prefer a closer match. Such judgments should be separated from outright meaning changes, extraction failures, and malformed affix combinations. The reported score measures agreement with the reference list. It cannot estimate independent reviewer agreement because a multi-reviewer annotation protocol was not run.

The difference in purpose between the two headline numbers is central. First-choice recovery evaluates the reconstruction of the known form from alternatives. First-choice substitution evaluates whether another licensed form is suitable. A model may improve on one without moving the other. The two-stage experiments show exactly this pattern under simultaneous masking. Using the recovery percentage as a proxy for the accuracy of paraphrasing would overstate what was tested.

@@ 4.3. Recovery under simultaneous masking
### 4.3.1. Paired transitions and phrase length

The paired recovery records quantify both improvements and reversals. Stage 2 improved 103 items that Stage 1 had not put first and moved 48 other items away from first place. It retained 820 correct choices and left 433 incorrect in both stages. The net outcome is 55 additional correct decisions. Reporting these four cells separates the improvement in the total from the variation in individual cases. For applications where one wants to preserve the benefit of both policies, these disagreeing cases are the first place to inspect.

The statistics for phrases must account for their length. Exact recovery requires all pieces in the span to be predicted correctly. Token accuracy weights a longer expression more heavily, because it yields more labels. The 100 phrases in the test contained 444 pieces, an average of 4.44 pieces per phrase. The baseline predicted 31 pieces correctly and recovered one complete phrase. The adapted span training predicted 236 pieces correctly and recovered 32 phrases. These gains are consistent with the second objective producing stronger inference when the entire expression is hidden. They do not show how accuracy varies with length or phrase frequency, since no stratified results were recorded.

To distinguish a learned contextual signal from frequency effects, a future analysis could group phrases by the number of times they or their constituent words occur in the training shards. A phrase not seen in the training sample presents a different challenge from an attested expression. The current exact duplicate check is at the sentence level. It permits vocabulary and phrase overlap, which is appropriate for the present adaptation study and should be kept in mind when discussing transfer to unseen expressions.

@@ 4.4. Lexical coverage and deployment cost
### 4.4.1. Coverage gains and limits of gloss inference

The measured denominator is 25,995 word positions. Unigram lookup covers 3620. The longest exact match covers 3716, adding 96 positions, while enabling the finite-state branch increases coverage to 6326. The effect from enabling morphology is therefore much larger on these inputs than the effect from length alone. This result is descriptive of recognized positions. The evaluation does not determine how many of the extra matches are linguistically correct or useful to a signer. Some recognized spans silently discard morphology when rendered as headwords, so the trace must be kept where those features matter.

The unmatched count after finite-state matching is 19,669, about three quarters of the positions. This is expected in part because the denominator includes items that may have no direct sign entry or independent lexical gloss. In an integrated pipeline, a syntactic or discourse module may treat such material differently. In the delivered implementation, unsupported forms remain available for fingerspelling after dictionary checks, making fallback behavior observable and preventing unlicensed replacements from being silently emitted.

The exploratory embedding error that motivated the safeguard is particularly informative. The nearest headword may have a high cosine score even when it would alter the content. Computing and caching more candidate vectors can improve retrieval efficiency. It does not resolve that semantic failure mode. Separating licensed substitutions from diagnostic nearest neighbors lets reviewers inspect those suggestions without presenting them to the user as verified output.

### 4.4.2. Runtime trade-offs by workload

The full model and distilled one differ both in inference architecture and in how their weights were obtained. The median speed advantage should therefore be read as an operational result for these two configurations. The release comparison uses the same short candidate lists and hardware, and the checkpoint-adapted path has a different score distribution from the standard distilled checkpoint. A controlled compression study would adapt both to the same samples and report the distribution across repeated CPU and GPU runs.

End-to-end measurements combine the scanner, finite-state matching, embedding query, candidate scoring and output formatting. Most units in the measured 18-input workload did not require a learned substitution. Repeated dictionary matches use different resources from difficult unknown-word cases. In the light configuration the omission of the embedding encoder particularly reduces the cost when the text is dominated by lookup and fallback. A deployment that processes more ambiguous spans could see a higher cost. Users can choose the full or light path without changing the lowercase fallback convention.

@@ 5.2. Scope and limitations
### 5.2.1. Sources of uncertainty

Several features of the experimental design limit the inference. The 18 labeled sentences give an empirical count for a particular local dictionary and target selection. The larger corpus partition provides a precise descriptive recovery estimate for the tested inputs, but it weights repeated families by their number of occurrences. Multiple items from shared domains and families can be correlated. The large sample size should not be confused with an equally large number of independent Uzbek senses.

The paired exact test models the number of changes in each direction among discordant cases. It is sensitive to the independence assumption and to the way the target was selected. To make uncertainty more realistic in a future run, lexical families and source shards can serve as clustering units. Repeated seeds would address uncertainty from optimization. For deployment where the strongest claim is robustness to new domains, entire domains can be held out and results reported per domain before being pooled.

Absence of a duplicate hash establishes that no identical normalized token sequence passed into both partitions. It does not identify overlapping paragraphs, copied statements with small edits, translations, or widely repeated clichés. A follow-up study could estimate near-duplicate rates with lexical signatures while retaining the fixed manifest and preventing repeated storage of source text. Such a check would complement rather than replace exact digest verification.

@@ Appendix A. Reproducibility
### Appendix A.1. From raw shards to stored measurements

1. Resolve the release revision and read the manifest. Verify the size and digest of each compressed source file. Retain that source directory for all subsequent experiments.
2. Produce the two ordered splits according to manifest position. Apply the fragment filter and digest-based duplicate check. Record the selected evaluation fragment hash together with its document identifier.
3. Use Stage 1 training and the lighter suffix routine for the normalized count table. Preserve the count artifact and the first saved checkpoint. Train Stage 2 on dictionary spans selected from the same training partition.
4. Reopen the evaluation sentences by document identifier and fragment digest. Recompute recovery, substitution, phrase reconstruction and lexical coverage using their documented candidate rules.
5. For timing, start separate CPU processes and set two compute threads. Report warm-up separately from scoring observations, and retain the exact model identifier for each mode.
6. Generate the manuscript tables from the checked JSON artifacts and the training figures from logged cross-entropy. The article can be rebuilt without reading the full corpus if the artifacts are already present.

The manifest, corpus sampler, evaluator and checkpoint hashes form a provenance chain. The article's recovery rankings come from the stored score report, while the recorded paired ranks identify which cases changed between full-mask stages. Training logs record loss per update and the optimizer step count. The versioned corpus files and local dictionaries are needed to reconstruct predictions. Large Parquet shards and weight files are retained locally.

### Appendix A.2. Recommended reporting schema for extensions

A replication should state the number of bytes and source files selected, the number of fragments read by training, the number of fragments selected for validation and test, and the eligible target or span count. It should also record how labels were obtained and how orthographic variants were normalized. Parameters should describe the frozen layers, effective batch size, masking policy, stopping rule and seed. Device claims should state host model, thread count, software versions, setting of the tokenizer and number of repetitions.

Per-example records can identify the hashed sentence, target offsets, label source, normalized candidates, rank for each method, and reason why a candidate was excluded. Such records allow coverage and ranking quality to be recalculated while avoiding a second public copy of every sentence. For gloss output, recording exact, finite-state, synonym and fallback routes permits targeted error analysis. Acceptability of semantic neighbors can be audited independently of their cosine score.

A deployment report should separate model load time, scoring time, lexicon cache construction, end-to-end time and peak or resident memory measurements. A multiprocessing or concurrent run can produce measurements that differ from a single request. The operating profile should also report the ratio of requests requiring any MLM work, because this proportion governs real user experience when the dictionary shortcut handles most inputs.
