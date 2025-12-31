# ✨ DataViz

**AI-Powered Data Visualization & Prediction Platform**

Transform your CSV data into stunning visualizations and accurate predictions using AI-driven analysis.

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

---

## 🚀 Features

### 📊 AI-Generated Visualizations
- **LLM-Powered Analysis**: Groq's Llama 3.1 examines your data and automatically recommends the best visualizations
- **Multiple Chart Types**: Bar, Pie, Line, Histogram, Boxplot, Scatter, Heatmap, and Violin plots
- **Smart Insights**: AI-generated insights about patterns, trends, and relationships in your data

### 🎯 ML Predictions
- **7+ Optimized Models**: Ridge, ElasticNet, Decision Tree, Random Forest, Gradient Boosting, Extra Trees, AdaBoost, K-Neighbors
- **Adaptive Hyperparameters**: Parameters automatically tune based on your dataset size
- **Comprehensive Metrics**: R², Adjusted R², RMSE, MAE, MAPE, Cross-Validation scores
- **Reliability Ratings**: Clear indicators of how trustworthy predictions are

### 📈 Visualization Features
- **Model Comparison Charts**: Compare all models side-by-side
- **Actual vs Predicted Plots**: See prediction accuracy visually
- **Residual Analysis**: Distribution, Q-Q plots, and pattern detection
- **Feature Importance**: Understand which features drive predictions

---

## 📁 Project Structure

```
DataViz/
├── app.py                 # Main Streamlit application
├── visualization.py       # LLM-powered visualization generator
├── predictionModel.py     # ML prediction models and metrics
├── dataPreprocessing.py   # Data preprocessing utilities
├── requirements.txt       # Python dependencies
├── .env                   # API keys (create this file)
└── data/
    └── train/
        └── train.csv      # Your data file
```

---

## 🛠️ Installation

### 1. Clone or Download the Project

```bash
cd "DS Project"
```

### 2. Create Virtual Environment (Recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Set Up API Key

Get a free API key from [Groq Console](https://console.groq.com/keys)

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_api_key_here
```

Or enter it directly in the app's sidebar.

---

## 🚀 Running the App

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

---

## 📖 How to Use

### 1. Upload Data
- Click "Choose a CSV file" in the sidebar
- Upload any CSV file with your data

### 2. Explore Data (📊 Data Overview Tab)
- View data statistics and preview
- Check column types and missing values

### 3. Generate Visualizations (📈 AI Visualizations Tab)
- Enter your Groq API key
- Click "Generate AI Visualizations"
- AI analyzes your data and creates relevant charts

### 4. Train Prediction Models (🎯 Predictions Tab)
- Select a numeric column to predict
- Click "Train Prediction Models"
- View model comparisons and metrics
- Check reliability ratings

### 5. View Insights (💡 Insights Tab)
- See AI-generated findings
- Review visualization and prediction summaries

---

## 📊 Model Metrics Explained

| Metric | Description | Good Value |
|--------|-------------|------------|
| **R² Score** | Variance explained by model | > 0.75 |
| **Adjusted R²** | R² penalized for features | > 0.70 |
| **RMSE** | Root Mean Squared Error | Lower is better |
| **MAE** | Mean Absolute Error | Lower is better |
| **CV Mean** | Cross-validation average | > 0.70 |
| **CV Std** | Cross-validation stability | < 0.05 |

### Reliability Ratings

- 🟢 **Excellent**: R² ≥ 0.90, CV Std < 0.03
- 🔵 **Very Good**: R² ≥ 0.85, CV Std < 0.05
- 🟡 **Good**: R² ≥ 0.75, CV Std < 0.08
- 🟠 **Moderate**: R² ≥ 0.60, CV Std < 0.10
- 🔴 **Low**: R² < 0.40

---

## 🔧 Configuration

### Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `GROQ_API_KEY` | Groq API key for LLM | Yes (for AI features) |

### Supported Data Formats

- CSV files with headers
- Numeric and categorical columns
- Date columns (auto-detected)

---

## 📦 Dependencies

- **streamlit** - Web application framework
- **pandas** - Data manipulation
- **numpy** - Numerical computing
- **matplotlib** - Static visualizations
- **seaborn** - Statistical visualizations
- **scikit-learn** - Machine learning models
- **scipy** - Scientific computing
- **requests** - HTTP requests for API
- **python-dotenv** - Environment management

---

## 🎨 UI Theme

The app features a modern dark theme with:
- **Primary Color**: Teal (#0d9488)
- **Accent Color**: Orange (#f97316)
- **Background**: Dark blue gradient
- **Typography**: Poppins & Fira Code fonts

---

## 📝 License

MIT License - Feel free to use and modify for your projects.

---

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Report bugs
- Suggest features
- Submit pull requests

---

## 📧 Support

For issues or questions, please open an issue in the repository.

---

**Built with ❤️ using Streamlit, Scikit-Learn, and Groq AI**

