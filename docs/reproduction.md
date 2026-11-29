# Reproduction protocol

Python 3.11.9.

Run: python -m pip install -r requirements.txt; python run.py
Sources: sklearn Digits, Wine, Breast Cancer; UCI Dry Bean dataset 602 (https://archive.ics.uci.edu/dataset/602/dry+bean+dataset). The script downloads the original archive and records SHA-256.
Protocol: five stratified seeds; disjoint fit/calibration/test; training-only scaler and ranges; six average bit budgets; logistic regression and linear SVM; compare uniform, normalized variance, weight-range, margin-based and three random allocations. Random policies are averaged within seed. Strict range eligibility and strict score-gap certificate. Decision agreement is not accuracy. Payload is theoretical feature bits only, excluding headers, scale metadata and transport.
Outputs: results/trials.csv, allocations.csv, summary.csv, metadata.json. The primary run completed 1680 rows and 30 exhaustive greedy-objective checks; no certificate violations. Dry Bean expected SHA256 0a64eff5be87f48c3dbbfc0a12a56c5d5b5167ef8e61cd45d69b3e7c7130c06f. Check metadata for all four datasets before accepting reproduction.
Limitations: certificate assumes in-range original features; the surrogate optimum is not an optimum for classification accuracy; margin and weight-range methods are empirically close. No claim of measured network savings or first-ever method.

## Receiver certification and progressive protocol
Run in order: run.py, receiver_audit.py, progressive.py, make_figures.py. Receiver and progressive scripts reuse the source acquisition and model training logic. Use the ORIGINAL upper endpoint T.max(0) in range checks, not lo + width; the earlier endpoint rounding unnecessarily excluded valid boundary observations. The receiver and progressive evaluations contain 640 and 120 rows. All assertions passed. Four datasets must appear in metadata.
At four average bits margin receiver certification is 65.18%, uniform 58.19%; progressive margin mean precision 4.3175 bits, relative payload 0.5614, certified 0.9023, agreement 0.9960. Weight-range 0.5621 relative payload; no claim of major improvement. Direct search is a negative ablation. Payload is a simulated accounting measure, not actual network traffic. Range flag is one bit; feedback at each nonterminal stage.

## Independent numerical validation
The prefix consistency check is included in the execution sequence. Independent integer-prefix reconstruction (120 policy/split rows) exactly reproduced original progressive decisions and final 8-bit fallback; all certificates verified; margin mean forward messages 3.3175; bit payload 0.5614, byte-padded ratio 0.7147, excluding headers and latency. Receiver-only model assumption explicit. This is not interval-arithmetic floating-point verification. 