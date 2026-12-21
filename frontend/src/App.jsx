import { useCallback, useEffect, useState } from "react";
import {
  Activity, Newspaper, TrendingUp, RefreshCw, Send,
  Database, Brain, AlertCircle, CheckCircle2, Clock,
} from "lucide-react";
import {
  ResponsiveContainer, LineChart, Line, XAxis, YAxis,
  CartesianGrid, Tooltip, Legend,
} from "recharts";
import "./App.css";

const API = "/api/v1";

async function request(path, options = {}) {
  const response = await fetch(`${API}${path}`, {
    headers: { "Content-Type": "application/json", ...options.headers },
    ...options,
  });

  const data = await response.json().catch(() => ({}));

  if (!response.ok) {
    const detail = typeof data.detail === "string"
      ? data.detail
      : JSON.stringify(data.detail || data);
    throw new Error(detail || `Request failed (${response.status})`);
  }

  return data;
}

function Metric({ icon: Icon, label, value, detail }) {
  return (
    <div className="metric-card">
      <div className="metric-top">
        <span>{label}</span>
        <Icon size={19} />
      </div>
      <strong>{value}</strong>
      <small>{detail}</small>
    </div>
  );
}

function App() {
  const [health, setHealth] = useState(null);
  const [models, setModels] = useState([]);
  const [articles, setArticles] = useState([]);
  const [articleCount, setArticleCount] = useState(0);
  const [articleResult, setArticleResult] = useState(null);
  const [forecastResult, setForecastResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [activeTab, setActiveTab] = useState("overview");

  const [article, setArticle] = useState({
    title: "",
    text: "",
    source: "",
    author: "",
    url: "",
    language: "en",
  });

  const [forecast, setForecast] = useState({
    target_name: "article_volume",
    model_name: "EXP-03b Holt-Winters",
    horizon: 7,
    frequency: "daily",
    interval_coverage: 0.8,
    historyText: "",
  });

  const loadDashboard = useCallback(async () => {
    setError("");
    try {
      const [h, m, a] = await Promise.all([
        request("/health"),
        request("/forecasting/models"),
        request("/articles?limit=50"),
      ]);
      setHealth(h);
      setModels(m.models || []);
      setArticles(a.articles || []);
      setArticleCount(a.count || 0);
    } catch (err) {
      setError(err.message);
    }
  }, []);

  useEffect(() => {
    loadDashboard();
  }, [loadDashboard]);

  async function submitArticle(event) {
    event.preventDefault();
    setLoading(true);
    setError("");
    setArticleResult(null);

    try {
      const payload = {
        title: article.title.trim(),
        text: article.text.trim(),
        source: article.source || null,
        author: article.author || null,
        url: article.url || null,
        language: article.language || null,
      };

      const result = await request("/articles/analyze", {
        method: "POST",
        body: JSON.stringify(payload),
      });

      setArticleResult(result);
      setArticle({ title: "", text: "", source: "", author: "", url: "", language: "en" });
      await loadDashboard();
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function submitForecast(event) {
    event.preventDefault();
    setLoading(true);
    setError("");
    setForecastResult(null);

    try {
      const history = forecast.historyText
        .split(/\r?\n/)
        .map((line) => line.trim())
        .filter(Boolean)
        .map((line) => {
          const [date, value] = line.split(",").map((part) => part.trim());
          if (!date || value === undefined || !Number.isFinite(Number(value))) {
            throw new Error(`Invalid history row: ${line}. Use date,value.`);
          }
          return { date, value: Number(value) };
        });

      if (history.length > 0 && history.length < 3) {
        throw new Error("Provide at least 3 historical observations.");
      }

      const payload = {
        target_name: forecast.target_name,
        model_name: forecast.model_name,
        horizon: Number(forecast.horizon),
        frequency: forecast.frequency,
        interval_coverage: Number(forecast.interval_coverage),
      };

      if (history.length) payload.history = history;

      const result = await request("/forecasts", {
        method: "POST",
        body: JSON.stringify(payload),
      });

      setForecastResult(result);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  const forecasts = forecastResult?.forecasts || [];
  const healthy = health?.status === "ok";

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon"><Brain size={23} /></div>
          <div>
            <strong>NewsPulse<span>AI</span></strong>
            <small>NEWS INTELLIGENCE</small>
          </div>
        </div>

        <div className="nav-label">WORKSPACE</div>
        {[
          ["overview", Activity, "Overview"],
          ["articles", Newspaper, "Article Analysis"],
          ["forecasting", TrendingUp, "Forecasting"],
        ].map(([id, Icon, label]) => (
          <button
            key={id}
            className={`nav-item ${activeTab === id ? "active" : ""}`}
            onClick={() => { setActiveTab(id); setError(""); }}
          >
            <Icon size={18} /> {label}
          </button>
        ))}

        <div className="sidebar-bottom">
          <div className="connection-label">API CONNECTION</div>
          <div className="connection-status">
            <span className={`status-dot ${healthy ? "online" : ""}`} />
            {healthy ? "Connected" : "Unavailable"}
          </div>
          <small>FastAPI · PostgreSQL</small>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div>
            <div className="eyebrow">NEWS INTELLIGENCE PLATFORM</div>
            <h1>
              {activeTab === "overview" ? "Dashboard Overview" :
               activeTab === "articles" ? "Article Analysis" : "Forecasting Studio"}
            </h1>
          </div>
          <button className="refresh-button" onClick={loadDashboard}>
            <RefreshCw size={16} /> Refresh
          </button>
        </header>

        {error && (
          <div className="alert error">
            <AlertCircle size={18} /> <span>{error}</span>
          </div>
        )}

        <section className="metrics-grid">
          <Metric icon={Activity} label="API STATUS" value={healthy ? "Healthy" : "Offline"}
            detail={health?.database === "ok" ? "Database connected" : "Check API/database"} />
          <Metric icon={Newspaper} label="STORED ARTICLES" value={articleCount}
            detail="Persisted article records" />
          <Metric icon={Brain} label="FORECAST MODELS" value={models.length}
            detail="Available forecasting strategies" />
          <Metric icon={Database} label="DATABASE" value={health?.database || "Checking"}
            detail="PostgreSQL connection" />
        </section>

        {activeTab === "overview" && (
          <>
            <section className="section-card">
              <div className="section-heading">
                <div>
                  <h2>Platform status</h2>
                  <p>Live application and pipeline availability</p>
                </div>
                <span className={`pill ${healthy ? "success" : "danger"}`}>
                  {healthy ? "Operational" : "Needs attention"}
                </span>
              </div>
              <div className="status-grid">
                <div><CheckCircle2 /><span>Analysis pipeline</span><b>{health?.analysis_pipeline_loaded ? "Loaded" : "Unavailable"}</b></div>
                <div><CheckCircle2 /><span>Forecasting pipeline</span><b>{health?.forecasting_pipeline_loaded ? "Loaded" : "Unavailable"}</b></div>
                <div><Database /><span>PostgreSQL</span><b>{health?.database || "Unknown"}</b></div>
              </div>
            </section>

            <section className="section-card">
              <div className="section-heading">
                <div><h2>Recent articles</h2><p>Latest persisted news records</p></div>
                <button className="text-button" onClick={() => setActiveTab("articles")}>Analyze article</button>
              </div>
              <ArticleTable articles={articles.slice(0, 6)} />
            </section>
          </>
        )}

        {activeTab === "articles" && (
          <div className="content-grid">
            <section className="section-card">
              <div className="section-heading">
                <div><h2>Analyze a news article</h2><p>Submit article content to the NLP pipeline</p></div>
              </div>
              <form onSubmit={submitArticle} className="form-stack">
                <label>Article title<input required maxLength="10000" value={article.title}
                  onChange={(e) => setArticle({ ...article, title: e.target.value })} /></label>
                <label>Article text<textarea required rows="8" value={article.text}
                  onChange={(e) => setArticle({ ...article, text: e.target.value })} /></label>
                <div className="two-columns">
                  <label>Source<input value={article.source} onChange={(e) => setArticle({ ...article, source: e.target.value })} /></label>
                  <label>Author<input value={article.author} onChange={(e) => setArticle({ ...article, author: e.target.value })} /></label>
                </div>
                <label>Article URL<input type="url" value={article.url}
                  onChange={(e) => setArticle({ ...article, url: e.target.value })} /></label>
                <button className="primary-button" disabled={loading}>
                  <Send size={16} /> {loading ? "Analyzing..." : "Analyze article"}
                </button>
              </form>
            </section>

            <section className="section-card">
              <h2>Analysis result</h2>
              {!articleResult ? (
                <div className="empty-state"><Brain size={30} /><p>Submit an article to see its AI analysis.</p></div>
              ) : (
                <div className="result-content">
                  <span className="pill success">{articleResult.status}</span>
                  <ResultValue label="Article ID" value={articleResult.article_id} />
                  <ResultValue label="Analysis run" value={articleResult.analysis_run_id} />
                  <ResultValue label="Sentiment" value={articleResult.sentiment?.label} />
                  <ResultValue label="Sentiment confidence" value={articleResult.sentiment?.confidence} />
                  <ResultValue label="Topic" value={articleResult.topic?.label} />
                  <ResultValue label="Topic confidence" value={articleResult.topic?.confidence} />
                  <ResultValue label="Entities processed" value={articleResult.entities_processed} />
                  <details><summary>Full API response</summary><pre>{JSON.stringify(articleResult, null, 2)}</pre></details>
                </div>
              )}
            </section>

            <section className="section-card full-width">
              <div className="section-heading"><div><h2>Article history</h2><p>Records retrieved from PostgreSQL</p></div></div>
              <ArticleTable articles={articles} />
            </section>
          </div>
        )}

        {activeTab === "forecasting" && (
          <div className="content-grid">
            <section className="section-card">
              <div className="section-heading">
                <div><h2>Generate forecast</h2><p>Configure the forecasting pipeline</p></div>
              </div>
              <form onSubmit={submitForecast} className="form-stack">
                <label>Forecast target
                  <select value={forecast.target_name} onChange={(e) => setForecast({ ...forecast, target_name: e.target.value })}>
                    <option value="article_volume">Article volume</option>
                    <option value="market_sentiment_index">Market sentiment index</option>
                    <option value="topic_volume">Topic volume</option>
                    <option value="company_volume">Company volume</option>
                    <option value="company_sentiment">Company sentiment</option>
                  </select>
                </label>
                <label>Forecast model
                  <select value={forecast.model_name} onChange={(e) => setForecast({ ...forecast, model_name: e.target.value })}>
                    {models.map((model) => <option key={model} value={model}>{model}</option>)}
                  </select>
                </label>
                <div className="two-columns">
                  <label>Horizon (days)<input type="number" min="1" max="365" value={forecast.horizon}
                    onChange={(e) => setForecast({ ...forecast, horizon: e.target.value })} /></label>
                  <label>Interval coverage<input type="number" min="0.01" max="0.99" step="0.01"
                    value={forecast.interval_coverage}
                    onChange={(e) => setForecast({ ...forecast, interval_coverage: e.target.value })} /></label>
                </div>
                <label>Historical observations (optional)
                  <textarea rows="7" placeholder={"One observation per line:\n2025-10-01,1389\n2025-10-02,1420\n2025-10-03,1350"}
                    value={forecast.historyText}
                    onChange={(e) => setForecast({ ...forecast, historyText: e.target.value })} />
                </label>
                <small className="field-hint">Provide at least 3 chronological date,value rows to use notebook history. Otherwise the API attempts to load history from PostgreSQL.</small>
                <button className="primary-button" disabled={loading || models.length === 0}>
                  <TrendingUp size={17} /> {loading ? "Generating..." : "Generate forecast"}
                </button>
              </form>
            </section>

            <section className="section-card">
              <h2>Forecast results</h2>
              {!forecastResult ? (
                <div className="empty-state"><TrendingUp size={30} /><p>Configure and generate a forecast to view results.</p></div>
              ) : (
                <div className="result-content">
                  <span className="pill success">{forecastResult.status}</span>
                  <ResultValue label="Forecast run ID" value={forecastResult.forecast_run_id} />
                  <ResultValue label="Model" value={forecastResult.model_name} />
                  <ResultValue label="Target" value={forecastResult.target_name} />
                  <ResultValue label="Forecast horizon" value={forecastResult.horizon} />
                  <ResultValue label="Saved predictions" value={forecasts.length} />
                  <ResultValue label="Validation" value={forecastResult.validation ? "Available" : "Not supplied"} />
                  <ResultValue label="Prediction intervals" value={forecastResult.interval_coverage ?? "Not returned"} />
                </div>
              )}
            </section>

            {forecasts.length > 0 && (
              <section className="section-card full-width">
                <div className="section-heading"><div><h2>Forecast visualization</h2><p>Predicted values by forecast date</p></div></div>
                <div className="chart-wrap">
                  <ResponsiveContainer width="100%" height={320}>
                    <LineChart data={forecasts}>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis dataKey="forecast_date" tickFormatter={(value) => value.slice(5, 10)} />
                      <YAxis />
                      <Tooltip />
                      <Legend />
                      <Line type="monotone" dataKey="predicted_value" name="Predicted value"
                        stroke="#6477ed" strokeWidth={3} dot={{ r: 4 }} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
                <div className="table-wrap"><table><thead><tr><th>Date</th><th>Prediction</th><th>Lower bound</th><th>Upper bound</th></tr></thead>
                  <tbody>{forecasts.map((row) => <tr key={row.forecast_date}>
                    <td>{row.forecast_date.slice(0, 10)}</td>
                    <td>{Number(row.predicted_value).toFixed(3)}</td>
                    <td>{row.lower_bound ?? "—"}</td><td>{row.upper_bound ?? "—"}</td>
                  </tr>)}</tbody></table></div>
              </section>
            )}
          </div>
        )}
        <footer>NewsPulse-AI · News analytics and forecasting · Advisory insights, not stock-price predictions</footer>
      </main>
    </div>
  );
}

function ResultValue({ label, value }) {
  return <div className="result-row"><span>{label}</span><strong>{value ?? "—"}</strong></div>;
}

function ArticleTable({ articles }) {
  if (!articles.length) return <div className="empty-state"><Clock size={24} /><p>No articles found.</p></div>;

  return (
    <div className="table-wrap">
      <table><thead><tr><th>ID</th><th>Title</th><th>Source</th><th>Created</th></tr></thead>
        <tbody>{articles.map((item) => <tr key={item.id}>
          <td>#{item.id}</td><td className="article-title">{item.title}</td>
          <td>{item.source || "—"}</td>
          <td>{item.created_at ? new Date(item.created_at).toLocaleDateString() : "—"}</td>
        </tr>)}</tbody>
      </table>
    </div>
  );
}

export default App;
