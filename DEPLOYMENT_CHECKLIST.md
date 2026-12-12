# Deployment and verification — IREF second revision

- Replace the working-tree contents with this release, preserving `.git` and any local credentials outside the repository. Do not retain obsolete scientific output files. Commit and push to the existing `main` branch after review.
- Keep the existing Render Web Service, repository, domain https://insolvency-model.onrender.com/ and branch. Build command: `pip install -r requirements.txt`. Start command: `streamlit run app.py --server.address 0.0.0.0 --server.port $PORT --server.headless true`. Do not create a new service.
- Check the Render build and deployment logs and open the existing domain. No live deployment was performed during archive preparation.
- Original balance-sheet scenario defaults: initial equity 8,000; stressed equity −12,061.25; final NPL 0.3109375; final scenario SCO/SCI ratio 2.240625. These are not HJB probabilities.
- Separate HJB default: w=8000/4500, inverse LCR=12300/15000=0.82, d=0.05; conditional probability 0.0392316157403 (display 3.9%).
- Manuscript baseline: equity=80,000, minimum equity=60,000, NCOF=115,000, eligible HQLA=120,000, NPL=0.10; see the authoritative inputs in `research/model_outputs_v4/sample_bank_inputs.csv`. Verify PD and capital crossings against `sample_bank_assessments.json` and `research/audit/decision_bank_boundaries.csv`.
- At reference liquidity capacity λ=2.50 (e.g. HQLA 15,000 and NCOF 37,500), PD is 100% and no continuing HJB policy is reported. An outside-domain nonabsorbed state must not be extrapolated.
- Confirm the three tabs, all eleven default interactive Plotly charts, and the decision audit (3,904/88,536 category changes, 4.41%). Test altered input values and the threshold selector.
- Run `python run_reproduction.py --verify`, `python -m pytest -q tests research/tests/test_operational_model.py` and `python tests/ui_static_smoke.py`.
- Keep the existing manuscript dashboard address. Record the deployed Git commit; tag the reviewed release if desired.
