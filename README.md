# Ads CTR Optimization using Thompson Sampling

A Reinforcement Learning project that applies the **Multi-Armed Bandit** framework to optimise ad campaign selection in real time maximising click-through rate (CTR) while minimising wasted impressions on underperforming campaigns.

---

## Problem Statement

In digital advertising, multiple campaigns compete for user impressions. Traditionally, A/B testing allocates traffic equally across all variants for a fixed period forcing equal exposure to both good and bad ads until the test concludes.

**The core challenge:** How do you identify the best-performing campaign *as fast as possible*, while minimising impressions wasted on poor ones?

This is the **Explore vs. Exploit** tradeoff: a classic Reinforcement Learning problem solved here using **Thompson Sampling**.

---

## Why Thompson Sampling over A/B Testing?

| | A/B Testing | Thompson Sampling |
|---|---|---|
| Traffic allocation | Fixed (equal split) | Adaptive (shifts to winners) |
| Learning | After experiment ends | Continuous, real-time |
| Wasted impressions | High (bad ads shown equally) | Low (bad arms deprioritised quickly) |
| Decision speed | Slow (waits for significance) | Fast (updates after every impression) |

Thompson Sampling maintains a **Beta distribution** for each campaign representing its estimated CTR. At each step it samples from these distributions and selects the campaign with the highest sample naturally balancing exploration (uncertain campaigns) and exploitation (known good campaigns).

---

## Dataset

**Source:** Kaggle: Ad Click-Through Rate Dataset  
**Size:** 463,291 impressions (training set)  
**Key columns used:**
- `campaign_id`: 10 unique ad campaigns (the "arms")
- `is_click`: binary reward signal (1 = clicked, 0 = not clicked)

**Preprocessing:**
- Dropped `product_category_2` (79% missing)
- Removed rows with null demographic data (~18K rows)
- Filled `city_development_index` nulls with column median
- Final cleaned dataset: 445,048 rows

---

## Methodology

### 1. Exploratory Data Analysis
Identified ground truth CTR per campaign to later validate bandit convergence:

| Campaign | True CTR | Impressions |
|---|---|---|
| 405490 | 9.09% | 92,168 |
| 404347 | 7.78% | 27,376 |
| 98970 | 7.67% | 33,904 |
| 360936 | 4.51% | 50,048 |

### 2. Train/Evaluation Split
Sorted by `DateTime` (preserving time order) and split:
- **80% (356,038 rows)** → Bandit simulation
- **20% (89,010 rows)** → Offline evaluation

Shuffling was deliberately avoided time order is critical for realistic bandit simulation.

### 3. Thompson Sampling Algorithm
For each campaign, tracked:
- **α (alpha)** = cumulative clicks + 1
- **β (beta)** = cumulative non-clicks + 1

At each impression:
1. Sample one value from `Beta(α, β)` for each campaign
2. Select the campaign with the highest sample
3. Update that campaign's α or β based on observed click

### 4. Offline Replay Evaluation
Since data is historical (not live), used the **Replay Method**:
- If the bandit's selected campaign matches the logged campaign → observe reward and update
- If not → skip (counterfactual reward is unknown)

This is the standard technique for offline bandit evaluation on logged data.

---

## Results

| Metric | Value |
|---|---|
| Total matched impressions | 15,540 |
| Total clicks captured | 1,181 |
| **Bandit CTR** | **7.60%** |
| **Average CTR (random policy)** | **6.90%** |
| **CTR Lift over random** | **+10.1%** |

### Convergence Plot

The bandit correctly identified **Campaign 405490** (true best CTR: 9.09%) as the top arm and rapidly concentrated selections on it, while minimising impressions on the worst performer (Campaign 360936, CTR: 4.51%).

![Convergence Plot](convergence_plot.png)

---

## Key Takeaways

- Thompson Sampling achieved a **10.1% CTR lift** over a random allocation policy
- The bandit converged to the true best arm (405490) within the first few thousand impressions
- The worst campaign (360936) was largely ignored after early exploration reducing wasted spend
- Offline replay is the correct evaluation strategy for historical logged bandit data

---

## Tech Stack

- Python 3.x
- Pandas, NumPy
- Matplotlib
- Random (Beta distribution sampling)

---

## How to Run

```bash
git clone https://github.com/Prerana-Bajoria/ads-ctr-thompson-sampling
cd ads-ctr-thompson-sampling
pip install -r requirements.txt
jupyter notebook thompson_sampling.ipynb
```

---

## Project Structure

```
ads-ctr-thompson-sampling/
│
├── thompson_sampling.ipynb   ← Full simulation notebook
├── convergence_plot.png      ← Bandit convergence visualisation
├── requirements.txt
└── README.md
```

---

## Author

**Prerana Bajoria**  
Associate Application Engineer II | 
[GitHub](https://github.com/Prerana-Bajoria) | [LinkedIn](https://linkedin.com/in/prerana-bajoria)
