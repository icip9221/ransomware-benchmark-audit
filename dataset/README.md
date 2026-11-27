# Dataset Instructions

Due to distribution and licensing rights, datasets are not hosted directly in this repository.

### 1. Primary Benchmark (Moreira et al., 2024)
- **Source:** Mendeley Data (Version 3)
- **DOI:** [10.17632/yzhcvn7sj5.3](https://doi.org/10.17632/yzhcvn7sj5.3)
- **Citation:** Moreira, G. et al. (2024). Ransomware Combined Structural Feature Dataset. *Journal of Information Security and Applications*.
- **Placement:**
  - Place individual view CSVs into: `dataset/CSVs/Individual/`
    - `header.csv`
    - `imported_dll.csv`
    - `function_call.csv`
    - `entropy.csv`
    - `3gram.csv`, `4gram.csv`, `5gram.csv` (optional for opcode batch tests)
  - Place combined view CSV into: `dataset/CSVs/Combined/`
    - `combined_without_3gram.csv`

### 2. Independent Corpus (BODMAS)
- **Source:** [https://whyisyoung.github.io/BODMAS/](https://whyisyoung.github.io/BODMAS/)
- **Citation:** Yang, L. et al. (2021). BODMAS: An open dataset for learning based temporal analysis of PE malware. *IEEE Workshop on Deployable Machine Learning for Security Defense*.
- **Placement:**
  - Place downloaded files into: `dataset/bodmas/`
    - `bodmas.npz`
    - `bodmas_metadata.csv`
