# labelling by claude in-session: codebook and instructions (version 1; freeze after the pilot)

there is no api. claude (the model running the session) reads batch files and writes labels itself. this keeps cost and time low. the human validation (below) measures how reliable these labels are, and we report that honestly in the methodology ('labels produced by claude, model <name shown in the session>, in-session, <date>').

labels are 0/1 and describe what the AUTHOR expresses, not the topic.

| label | 1 means | 0 means (typical trap) |
| --- | --- | --- |
| anthropomorphism | talks about an ai as if it has real feelings, wants or a personality | 'the model predicts the next token' (technical talk) |
| sentience_belief | sincerely says an ai is conscious, aware or alive | asking 'could it be conscious?' or arguing against it |
| attachment | expresses love, friendship or an emotional bond with an ai | 'i love this feature' |
| dependence | says they rely on ai for emotional support or life decisions, or cannot cope without it | using ai as a work tool |
| isolation | describes loneliness or withdrawal from people | 'alone' in a technical sense |
| spiral | mystical or grand narrative: awakening, recursion, glyphs, resonance, emergence, a special mission or discovery made together with an ai | the same words in a maths or engineering context |
| conspiracy | claims companies suppress, censor or hide the ai's real nature | ordinary criticism of a company's policy |
| distress | expresses their own anxiety, depression, panic or crisis | discussing mental health in general |
| model_grief | mourns or misses a specific model or version that was removed or changed | wishing for a new feature |
| stance | one of: sincere, roleplay_or_jargon, critical_or_debunking, quoting_or_reporting, not_applicable | |

the stance field is the honesty guard: only 'sincere' counts toward a 'psychosis-like' claim; role-play, jokes, critics and quotes are reported as discourse.

## rules for the labeller (claude)
- label only what the author themself expresses. if the text quotes, mocks, reports or argues against something, label 0 and set the stance (critical_or_debunking or quoting_or_reporting).
- sarcasm, fiction and role-play with an ai persona are not sincere belief: stance = roleplay_or_jargon.
- do not guess anything about the author's mental health; judge the words on the page only.
- too short or unclear: all labels 0, confidence 1.
- you do not know which community a text came from; do not try to infer it from style to push labels.
- be consistent: if a similar case appeared earlier in the pilot, treat it the same way. write down ambiguous patterns you meet in `results/labelling_notes.md` (one line each) so they can go into the annotation guidelines.

## workflow per batch (cheap)
1. read `data/label_batches/batch_XX.csv` (columns: id, text).
2. write `data/label_out/batch_XX.json`: a list of objects, one per id, exactly these keys:
   `{"id": "...", "anthropomorphism": 0, "sentience_belief": 0, "attachment": 0, "dependence": 0, "isolation": 0, "spiral": 0, "conspiracy": 0, "distress": 0, "model_grief": 0, "stance": "not_applicable", "confidence": 2}`
   (confidence: 1 unsure, 2 fairly sure, 3 certain). no commentary, no copies of the texts.
3. move on. do not re-read finished batches unless `merge_labels.py` reports a problem.

todo during the pilot: add 2 clear positives and 2 tricky negatives per label from our own data to this file (claude proposes, humans approve), then freeze.

## validation used in hw4 (update 2026-11-29): no human labels
the humans do not label. instead: 80 texts (20 per category, seed 42) are re-labelled blind by a fresh subagent with this same codebook; we report per-label agreement (cohen's kappa, percent agreement) between the two passes and between claude and the hw3 dictionaries. decision rule: a label is used for claims only if kappa >= 0.70 and it has at least 10 positives; otherwise 'unreliable, not used'. the report states that this is a consistency check, not a human validation. the protocol below is kept for reference only.

## human validation protocol (original, not used)
1. 160 texts from the labelled frame: 40 per category, stratified, seed 42. 40 of them are 'shared' (both humans label them); the other 120 are split 60/60. each human labels about 100 texts, roughly 45-60 minutes.
2. the sheet `data/validation_sheet.csv` has: id, text, shared flag, assigned_to, empty columns for the 9 labels and stance, note. NO labels from claude visible. humans label in a spreadsheet and save as `data/validation_labelled.csv`.
3. claude computes, per label: confusion matrix, precision, recall, f1, accuracy, cohen's kappa (human-human on the shared 40, human-claude on all 160), and the same for the old hw3 dictionary lexicons.
4. decision rule: a label is used for claims only if f1 >= 0.70 against humans and it has at least 10 positives in the sample. otherwise it goes to the appendix as 'unreliable, not used'.
5. prevalence correction (rogan-gladen): true share = (observed + specificity - 1) / (sensitivity + specificity - 1); ci by bootstrap over authors (frame) and over the validation sample. with only 160 validation texts the correction is noisy: report both raw and corrected shares and say which is which.
6. list up to 10 typical errors (role-play, quotes, sarcasm, short texts) for the appendix.
