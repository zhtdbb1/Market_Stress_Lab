"""Build the one-page proposal and research report from the saved experiment."""
from pathlib import Path
import json
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Image, Table, TableStyle
from xml.sax.saxutils import escape

ROOT=Path(__file__).resolve().parents[1]
res=json.loads((ROOT/"results/evaluation.json").read_text())
meta=json.loads((ROOT/"data/metadata.json").read_text())
demo=json.loads((ROOT/"results/docker_demo.json").read_text())
styles=getSampleStyleSheet()
styles["Title"].textColor=colors.HexColor("#10283F")
styles["Heading1"].textColor=colors.HexColor("#10283F")
styles["Heading2"].textColor=colors.HexColor("#007F83")
styles["BodyText"].fontSize=10.5
styles["BodyText"].leading=14.3
styles["BodyText"].spaceAfter=9

def p(value, style="BodyText"):
    """Build a styled paragraph."""
    return Paragraph(value,styles[style])

def table(rows,widths):
    """Build an aligned research results table."""
    value=Table(rows,colWidths=widths,repeatRows=1,hAlign="LEFT")
    value.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#10283F")),
        ("TEXTCOLOR",(0,0),(-1,0),colors.white),
        ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor("#EFF6F6"),colors.white]),
        ("FONTSIZE",(0,0),(-1,-1),9),
        ("ALIGN",(1,1),(-1,-1),"RIGHT"),
        ("TOPPADDING",(0,0),(-1,-1),8),
        ("BOTTOMPADDING",(0,0),(-1,-1),8),
    ]))
    return value

def footer(canvas,doc):
    """Add course identification and page number."""
    canvas.setFont("Helvetica",8)
    canvas.setFillColor(colors.HexColor("#40566C"))
    canvas.drawString(48,25,"Columbia  /  5560 Generative AI  /  Haotian Zhu")
    canvas.drawRightString(564,25,str(doc.page))

def save(name,story):
    """Write a US Letter PDF to the deliverable directory."""
    doc=SimpleDocTemplate(str(ROOT/"docs"/name),pagesize=(612,792),leftMargin=48,
                          rightMargin=48,topMargin=40,bottomMargin=42,
                          title="Generative Market Stress Lab",author="Haotian Zhu")
    doc.build(story,onFirstPage=footer,onLaterPages=footer)

source='The <link href="https://mba.tuck.dartmouth.edu/pages/faculty/Ken.French/data_library.html" color="#007F83">Kenneth French Data Library</link> provides value-weighted daily returns for 12 US industry portfolios and daily Fama-French research factors.'
save("Proposal.pdf",[
    p("Generative Market Stress Lab","Title"),
    p("Project proposal  |  Haotian Zhu (Hz3102)"),
    p("Research question","Heading2"),
    p("Can a conditional generative model capture portfolio downside and industry co-movement more faithfully than historical block resampling and a daily Gaussian model?"),
    p("Application","Heading2"),
    p("The user supplies an industry allocation and chooses a recent market regime. The tool generates multiple 63-session joint return paths and reports plausible portfolio outcomes, peak-to-trough losses, and which industries drive the worst outcomes. The demo compares an equally weighted allocation with an allocation concentrated in business equipment, financials, and utilities."),
    p("Dataset and experimental design","Heading2"),
    p(source+" Historical windows will be split chronologically into training, validation, and test periods. Regimes will be based on market conditions observed before each scenario begins. Evaluations will compare terminal fifth percentiles, median drawdowns, and cross-industry correlations across models and regimes."),
    p("Generative contribution","Heading2"),
    p("A conditional variational autoencoder learns a distribution over joint industry paths. Sampling its latent space produces multiple potential outcomes from the same starting condition. A training-only covariance adjustment will be evaluated alongside the unadjusted model, with historical and Gaussian comparators."),
    p("Deliverables","Heading2"),
    p("The Dockerized FastAPI app will expose health, metadata and simulation endpoints. The source repository will include pinned inputs, fitted artifacts, model training, evaluation, and run instructions. The report will explain methods, results and limitations. The presentation will demonstrate both portfolios under the same simulated market paths."),
])
story=[
    p("Generative Market Stress Lab","Title"),
    p("Final project report  |  Columbia 5560 Generative AI  |  Haotian Zhu (Hz3102)"),
    p("A conditional simulator for portfolio stress analysis","Heading1"),
    p("The application generates daily joint return scenarios for 12 US industries across 63 trading sessions. Users set their portfolio allocation and the observed starting market regime, then compare return distributions, drawdowns and industry contributions in the simulated loss tail."),
    p("Main finding","Heading2"),
    p("The raw conditional VAE understated cross-industry correlation and frequently produced narrow downside tails. Training-only covariance calibration reduced daily correlation error in all three regimes and improved the high-volatility fifth percentile relative to both baselines. Historical blocks were closer in the normal regime, and all models showed tradeoffs following selloffs."),
    p("Data and time splits","Heading2"),
    p(source+" The app uses the pinned October 2026 vintage. The parser reads the first value-weighted daily table, filters missing-value sentinels, converts percentage values to decimal returns, and joins the dates to market excess returns and the risk-free rate. The market total return is Mkt-RF + RF."),
    table([["Split","Dates","Normal","High volatility","Selloff"],
           *[[name.capitalize(),f"{bounds[0]//10000}-{bounds[1]//10000}",
              *[str(meta["window_counts"][name][r]) for r in ("normal","high_volatility","selloff")]]
             for name,bounds in meta["splits"].items()]],[103,105,94,110,92]),
    Spacer(1,14),
    p("Defining the starting condition","Heading2"),
    p("A selloff is a compounded market return of -5% or less over the 21 sessions before the path begins. Among other windows, high volatility means the prior 21-day sample standard deviation times the square root of 252 meets the training 80th percentile (18.74%). Remaining origins are normal. A path's 63 outcomes must lie entirely within its split. Training uses every fifth eligible origin and validation checkpoint selection uses every fifth validation origin. Testing uses all eligible starts and checks a disjoint subset separately."),
    PageBreak(),
    p("Model and scenario accounting","Heading1"),
    p("Conditional variational autoencoder","Heading2"),
    p("Each path is encoded as 756 standardized daily log returns. Scaling uses the training mean and standard deviation per industry. The encoder takes the flattened path and a one-hot regime label. A 96-unit tanh layer produces the means and log variances of a 24-dimensional diagonal Gaussian. Reparameterization samples z = mean + standard deviation times standard-normal noise. The decoder takes z and the regime to produce a 756-dimensional reconstruction through a 96-unit tanh layer."),
    p("The training objective adds squared reconstruction error divided by twice the fixed decoder variance (0.40 squared) to the KL divergence from the encoder distribution to a standard normal, then divides by 756. NumPy implements forward passes, backpropagation, and Adam. Training uses seed 420, 64-path batches, learning rate 0.001 and up to 65 epochs, with 12 epochs of patience. The selected checkpoint is epoch "+str(meta["best_epoch"])+". At inference the decoder receives a fresh standard-normal draw and adds Gaussian decoder noise in standardized coordinates."),
    p("Calibration and comparators","Heading2"),
    p("The calibrated model estimates the mean and daily covariance of 2,000 raw generated paths per regime using seed 811. It centers and whitens generated daily log returns with the simulated Cholesky factor, then recolors them with the Cholesky factor of the regime's training covariance and adds the training mean. The mapping matches first and second daily moments in the calibration sample. The nonlinear decoder continues to generate the underlying temporal path structure. Calibration uses no validation or test outcomes."),
    p("Historical blocks sample entire 63-session training windows with replacement within a regime. Gaussian simulation draws independent daily log-return vectors with the same regime-level mean and covariance used by calibration. This Gaussian benchmark preserves same-day dependence and treats days as independent. All generators are transformed to simple returns before portfolio evaluation."),
    p("Portfolio calculations","Heading2"),
    p("For daily rebalancing, next wealth equals current wealth times one plus the weighted daily sector returns. Contributions accumulate each day's opening wealth times the sector's weighted return, so their sum equals terminal wealth minus one. Maximum drawdown is the greatest percentage decline from a prior wealth peak, including starting wealth of one. Tail contributions average across the worst 5% of paths. The fan chart displays pointwise percentiles of wealth."),
    p("Validation","Heading2"),
    p("Finite differences verify the training gradients. Automated checks confirm seeded reproducibility and exact contribution reconciliation. The Docker image starts without credentials or a runtime data download. HTTP smoke checks exercised health, catalog, OpenAPI, successful simulation and rejection of invalid weights."),
    PageBreak(),
    p("Held-out results","Heading1"),
    p("Each method generates 3,000 paths per starting regime with seed 420. We compare each simulation against the same observed test paths. Daily correlation error is the mean absolute off-diagonal difference across the 12-industry correlation matrices. The return and drawdown metrics below use the equally weighted portfolio."),
    Image(str(ROOT/"results/tail_comparison.png"),width=505,height=205),
    Spacer(1,6),
]
methods=[("observed","Observed"),("cvae","Calibrated CVAE"),("cvae_raw","Raw CVAE"),("historical","Historical blocks"),("gaussian","Gaussian")]
rows=[["Method","Normal DD","High vol. DD","Selloff DD","Correlation MAE*"]]
for method,name in methods:
    items=[g["methods"][method] for g in res["groups"].values()]
    rows.append([name,*[f"{i['portfolios']['equal_weight']['summary']['median_max_drawdown']:.2%}" for i in items],
                 f"{sum(i['correlation_mae'] for i in items)/3:.3f}"])
story += [table(rows,[115,88,88,88,125]),Spacer(1,9),
          p("* Mean of the three regime-level correlation errors. DD is median maximum drawdown."),
          p("High-volatility fifth percentiles were -9.14% observed, -10.37% calibrated CVAE, -13.48% historical and -13.89% Gaussian. After selloffs, the raw model's fifth percentile was numerically closer than the calibrated model's, although the raw model's drawdowns and correlation errors were much less representative. The calibrated model improved tail agreement with the historical and Gaussian benchmarks in this regime but still overstated terminal downside against the overlapping test sample."),
          p("The 1,950 test windows overlap. A 63-session stride leaves 21 normal, 4 high-volatility and 6 selloff windows. The selloff fifth percentile moves from -3.36% with overlapping windows to +1.99% in the disjoint slice. The sample counts and sensitivity limit conclusions about true conditional tail probabilities."),
          PageBreak(),
          p("Portfolio demo and deployment","Heading1"),
          p("Both allocations use the same simulated market paths. The technology tilt places 60% in BusEq, 20% in Money and 20% in Utils. The comparison allocation weights all 12 sectors equally."),
          Image(str(ROOT/"results/selloff_wealth_fan.png"),width=505,height=183),
          Spacer(1,8)]
demo_rows=[["Allocation","Fifth percentile","Worst 5% mean","Median drawdown"]]
for key,name in [("technology_tilt","Technology tilt"),("equal_weight","Equal weight")]:
    row=demo[key]["summary"]
    demo_rows.append([name,*[f"{row[k]:.2%}" for k in ("p05_return","worst_5pct_mean_return","median_max_drawdown")]])
story += [table(demo_rows,[140,125,116,123]),Spacer(1,8),
          p("Table shows the tested Docker endpoint with 1,000 scenarios and seed 420. Figure uses 3,000 scenarios from the same evaluation protocol."),
          p("Run and reproduce","Heading2"),
          p("The project root contains the Dockerfile, API source, trained weights, study data and experiment scripts. Build with <font face='Courier'>docker build -t market-stress-lab .</font> then start with <font face='Courier'>docker run --rm -p 8000:8000 market-stress-lab</font>. Swagger UI at /docs allows interactive requests. /catalog lists data and regime metadata. /simulate returns scenario examples, summary statistics, tail attribution and a wealth fan. /health checks readiness."),
          p("Limits and next experiment","Heading2"),
          p("Returns use revised historical data and overlapping windows. Portfolios assume daily rebalancing before costs. Regime definitions depend on the starting market window, and the app learns from historical US industry portfolios. A follow-up experiment should compare calibration with a volatility-aware time series baseline on multiple independently defined test periods and evaluate cross-industry co-crashes directly."),
          p("Source and references","Heading2"),
          p(source+' The VAE uses the reparameterized variational objective described by <link href="https://arxiv.org/abs/1312.6114" color="#007F83">Kingma and Welling, Auto-Encoding Variational Bayes</link>. All numerical results are reproduced from results/evaluation.json or results/docker_demo.json.')]
save("Final_Report.pdf",story)
