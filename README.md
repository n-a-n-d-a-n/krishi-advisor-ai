# 🌾 KrishiAdvisor AI - कृषी सल्लागार

> **AI-powered crop price prediction & farm profit optimization for Maharashtra farmers**
> Built as a Hackathon Prototype · Team of 4 · March 2026

[![Live Demo](https://img.shields.io/badge/Live%20Demo-krishi--advisor--ai.onrender.com-brightgreen?style=flat&logo=render)](https://krishi-advisor-ai.onrender.com)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)](https://python.org)
[![Flask](https://img.shields.io/badge/Flask-3.1.3-000000?style=flat&logo=flask)](https://flask.palletsprojects.com)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8.0-F7931E?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![SQLite](https://img.shields.io/badge/SQLite-3-003B57?style=flat&logo=sqlite)](https://sqlite.org)
[![Advisor checks](https://github.com/n-a-n-d-a-n/krishi-advisor-ai/actions/workflows/advisor.yml/badge.svg)](https://github.com/n-a-n-d-a-n/krishi-advisor-ai/actions/workflows/advisor.yml)

---

## 🌐 Live Demo

**[https://krishi-advisor-ai.onrender.com](https://krishi-advisor-ai.onrender.com)**

> Note: Hosted on Render free tier - may take 30–60 seconds to wake up on first visit.

---

## What does the advisor compare?

A higher forecast price can still leave a farmer with less income after storage and spoilage. This Marathi and English prototype compares selling now, storing for one to four months, selling half now and processing supported crops. It ranks the scenarios by estimated profit.

### A reproducible example

The [scenario test](test_advisor.py) uses 100 kg of onions, a current price of ₹10/kg, production cost of ₹4/kg, medium temperature and zero transport and storage charges. It fixes the four monthly prices at ₹12, ₹11, ₹11 and ₹13 to isolate the arithmetic.

| Scenario | Quantity sold | Estimated profit |
| --- | ---: | ---: |
| Sell today | 100 kg | ₹600 |
| Store one month | 93 kg | ₹716 |
| Store four months | 72 kg | ₹536 |
| Sell half today and store half for one month | 96.5 kg | ₹658 |

Month four has the highest price, but month one yields the highest profit. These are illustrative inputs. The model uses historical data and simplified assumptions. Check current local prices and costs before relying on a scenario.

### Check the onion calculation

The example charges production costs on all 100 kg, including the onions lost in storage. At ₹4/kg that is ₹400 in every row.

- **One month** — 93 kg × ₹12 − ₹400 = ₹716.
- **Four months** — 72 kg × ₹13 − ₹400 = ₹536.
- **Split sale** — 50 kg × ₹10 + 46.5 kg × ₹12 − ₹400 = ₹658.

After [setup](#-getting-started), run the focused check from the repository root.

```bash
python -m pytest -q test_advisor.py::test_zero_costs_and_partial_storage
```

The test sends both form and JSON requests to `/api/predict`. It checks the top profit, total cost, partial-sale profit and 3.5 kg loss on the stored half. It substitutes fixed prices so the result measures the strategy calculations independently of forecast accuracy.

## ✨ Features

- 🤖 **AI Price Prediction** - 30 crop-specific ensemble ML models (Gradient Boosting + Random Forest + Ridge) trained on 25 years of Maharashtra price data (2000–2024)
- 📊 **Strategy Comparison** - Ranks Sell Now / Store 1 – 4 months / Partial / Process strategies by profit, ROI, and risk
- 🦠 **Storage scenarios** - Compare time and temperature assumptions with explicit costs and saleable quantities.
- 🌐 **Bilingual UI** - Full Marathi + English interface throughout
- 🧑‍🌾 **Farm Management** - Stock tracking, sales history, profit dashboard
- 🔌 **REST API** - `/api/predict` endpoint for integration with mobile apps or WhatsApp bots

---

## 🧠 ML Model Architecture

Each of the **30 crop-specific models** is a weighted ensemble:

```
Final Price = 0.55 × GradientBoosting + 0.35 × RandomForest + 0.10 × Ridge
```

### Key Innovation - Year-over-Year (YoY) Feature Engineering

The model combines same-month prices from prior years with recent monthly prices and seasonal features. Optional prices in the form refer to the preceding three months, oldest first.

**23 features per sample:**
- Same-month prices for last 1, 2, 3 years (`sm1`, `sm2`, `sm3`)
- Year-over-year % change (`yoy_chg`, `yoy2_chg`)
- Seasonal index, peak-month distance, month rank
- sin/cos harmonic seasonality (4 features)
- Annual trend, rolling momentum (3M vs 6M), volatility index
- Normalised price level vs 5-year average

### Reading model results

[Training code](train_models.py) uses [the bundled monthly dataset](data/maharashtra_crop_prices.csv). The R² and MAPE in the saved metadata describe fit on training rows. The separate `cv_mae` field summarizes time-split errors. Preprocessing and aggregate features use the full series, so these figures may overstate performance on future data. For example, [onion metadata](models/onion_meta.json) reports a training MAE of ₹3.23/kg and a time-split MAE of ₹14.11/kg. A future evaluation should fit preprocessing and feature statistics separately inside each training window.

### Storage assumptions

[The scenario engine](ai_engine.py) uses a common linear loss assumption across crops for the four-month horizon. Low, medium and high temperatures add 5%, 7% and 10% loss per month respectively. For partial sales the loss applies only to the stored half. Storage type is an inventory field. It does not alter the forecast.

## 🌱 Crops Covered (30 Total)

| Category | Crops |
|----------|-------|
| Vegetables | Onion, Tomato, Potato, Cauliflower, Cabbage, Brinjal, Okra, Peas, Carrot, Radish, Spinach |
| Fruits | Mango, Grapes, Banana, Orange, Pomegranate, Guava, Lemon, Coconut, Strawberry, Papaya, Watermelon |
| Spices | Chilli, Garlic, Ginger, Turmeric |
| Grains | Wheat |
| Cash Crops | Soybean, Cotton, Sugarcane |

---

## 🗂️ Project Structure

```
krishi-advisor-ai/
├── app.py
├── ai_engine.py
├── train_models.py
├── build_dataset.py
├── database.py
├── data_fetcher.py
├── fetch_api_data.py
├── requirements.txt
├── render.yaml
├── vercel.json
├── README.md
├── models/
│   ├── banana_model.pkl
│   ├── banana_scaler.pkl
│   ├── banana_meta.json
│   ├── ... (29 more crops)
│   ├── _summary.json
│   └── training_summary.json
├── data/
│   ├── maharashtra_crop_prices.csv
│   └── large_dataset.csv
├── templates/
│   ├── base.html
│   ├── home.html
│   ├── dashboard.html
│   ├── advisor.html
│   ├── stock.html
│   ├── sales.html
│   ├── login.html
│   ├── register.html
│   ├── profile.html
│   └── about.html
└── uploads/
```

---

## 🚀 Getting Started

Use Python 3.12 in a virtual environment. **Existing installations** should back up their SQLite file outside the checkout before pulling changes. Point `KRISHI_DB_PATH` to that persistent copy to retain accounts and inventory. For a fresh demo, set the path to a new file. The app initializes 30 crops, four years of synthetic reference prices and no accounts or stock. Training uses the separate CSV dataset.


```bash
# 1. Clone the repo
git clone https://github.com/n-a-n-d-a-n/krishi-advisor-ai.git
cd krishi-advisor-ai

# 2. Install dependencies
pip install -r requirements.txt

```

For a fresh demo on macOS or Linux, use

```sh
KRISHI_DB_PATH="$HOME/krishi-demo/krishi.db" python app.py
```

On Windows PowerShell, use

```powershell
$env:KRISHI_DB_PATH = Join-Path $HOME "krishi-demo/krishi.db"
python app.py
```

Open `http://localhost:5000`

> Pre-trained models are included - no need to retrain.

---

## 🔌 API

### `POST /api/predict`
```json
{
  "crop_name": "onion",
  "quantity": 500,
  "current_price": 12.5,
  "production_cost": 6.0,
  "transport_cost": 2.0,
  "storage_cost": 1.5,
  "temperature": "medium"
}
```

The API accepts JSON or form input. Use the exact English crop name, a positive quantity in kg and a positive current price in ₹/kg. Costs can be zero. Optional `past_price_1`, `past_price_2` and `past_price_3` mean three, two and one month ago. Invalid scenarios return HTTP 400.

### `GET /api/crops`
Returns all 30 supported crops with Marathi names.

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | Flask 3.1.3 |
| ML | scikit-learn 1.8.0 (GBR, RFR, Ridge, TimeSeriesSplit) |
| Data | Pandas 3.0.1, NumPy 2.4.3 |
| Database | SQLite 3 |
| Frontend | Jinja2 + Bootstrap (Marathi + English) |
| Deployment | Render |

---

## 🗺️ Roadmap

- [ ] Live AGMARKNET API integration
- [ ] Weather feature integration (IMD monsoon data)
- [ ] WhatsApp chatbot interface
- [ ] Farmer-to-buyer marketplace

---

## 👥 Team

Built by team Harvest Helions(Dev Lohiya, Harish Panpaliya, Radhyeshyam Lahoti, Nandan Kabra) of 4 as a Hackathon prototype - Maharashtra, India · March 2026

---

## Run the checks

```sh
python -m pip install pytest
python -m pytest -q
```

Tests use temporary databases. They cover startup, concurrent stock sales, sign-in migration, prediction validation, monthly inputs, storage comparisons and fallback behavior.

## 🙏 Data Sources

- [AGMARKNET](https://agmarknet.gov.in) - Maharashtra APMC market price patterns
- [NHB Horticulture Statistics](https://nhb.gov.in) - baseline data
- [ICAR CIPHET](https://ciphet.in) - post-harvest spoilage benchmarks
- [IMD](https://imd.gov.in) - monsoon seasonal patterns


### Hosted sessions and storage

Set `KRISHI_SECRET_KEY` to a persistent random secret shared by all application
workers. Local development generates a temporary signing key when this variable
is absent. Changing the key signs users out. Set `KRISHI_DB_PATH` to the
SQLite file on a persistent writable volume. Back up the active database before
switching paths. A fresh database initializes its own schema and crop catalog.
