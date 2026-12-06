# Privacy Models Laboratory

Interactive Streamlit demonstration of **k-anonymity, l-diversity and t-closeness** using a fully synthetic health-style dataset.

## Features
- Synthetic Age, ZIP, Gender, Occupation and sensitive Condition attributes.
- Configurable quasi-identifiers and k, l and t thresholds.
- Age, ZIP, Gender and Occupation generalization.
- Optional simple suppression of records in initially undersized classes.
- k-anonymity via minimum equivalence-class size.
- Distinct l-diversity plus entropy/effective-diversity diagnostics.
- t-closeness via normalized one-dimensional Earth Mover's Distance (EMD) over a fixed sorted category order.
- Interactive charts for class sizes, diversity, entropy, t-distance and local/global sensitive distributions.
- CSV exports for source data, transformed data, class metrics and assessment summary.

## Run locally
Python 3.9+ recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
Open http://localhost:8501.

## Usage
1. Set the number of synthetic records and random seed.
2. Select quasi-identifiers and sensitive attribute.
3. Choose k, l and t thresholds.
4. Select generalization levels for the QIs.
5. Optionally enable simple suppression.
6. Explore the seven dashboard tabs and export CSVs.

## Definitions
- **k-anonymity:** every QI equivalence class contains at least k records.
- **Distinct l-diversity:** every equivalence class contains at least l distinct sensitive values. Entropy H and 2^H are also reported as diagnostics, not pass/fail criteria.
- **t-closeness:** each class's sensitive-value distribution is compared with the global distribution. The maximum normalized 1-D EMD must be at most t.

## Methodological limitations
The dataset is synthetic; it contains no real patient or personal records. This is an educational tool, not a legal compliance assessment or a guarantee against re-identification. The t-closeness score depends on the chosen category ordering and distance convention. For nominal categories without a meaningful order, a domain-appropriate ground distance may be preferable. Suppression is a simple teaching strategy, not an optimal anonymization method. The app does not implement formal risk models, linkage attacks, differential privacy, privacy proofs or utility optimization. Passing all thresholds does not prove that data is safe to publish.

## Potential extensions
Automatic hierarchy search, utility-aware anonymization, recursive/entropy l-diversity as separate criteria, alternative t-closeness distances, information-loss metrics, linkage attack demonstrations and downloadable PDF reports.
