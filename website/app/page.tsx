const researchAreas = [
  {
    title: "Classification",
    text: "Compare classical baselines and transformer encoders on clean, held-out text with task-aligned metrics.",
  },
  {
    title: "Robustness",
    text: "Measure deterministic character, word, formatting and truncation perturbations at documented severities.",
  },
  {
    title: "Adaptive intelligence",
    text: "Evaluate calibrated routing, robustness-aware escalation and abstention against static baselines.",
  },
];

export default function Home() {
  return (
    <main className="shell">
      <nav className="nav" aria-label="Primary navigation">
        <div className="brand">TransformerBench <span>AI</span></div>
        <div className="navlinks">
          <a href="#research">Research</a>
          <a href="#status">Status</a>
          <a href="#results">Results</a>
          <a href="#reproducibility">Reproducibility</a>
        </div>
      </nav>

      <section className="hero">
        <div>
          <div className="eyebrow">Intelligence Beyond Accuracy</div>
          <h1>Test the cost of being correct.</h1>
          <p className="lede">
            A reproducible research laboratory for transformer text classification that joins predictive quality,
            uncertainty calibration, input corruption and deployment constraints.
          </p>
        </div>
        <aside className="status" id="status">
          <strong>Project status: implemented foundations; experiments pending</strong>
          <p>No scientific benchmark values are represented on this site. Smoke tests validate software only.</p>
        </aside>
      </section>

      <section className="sections" id="research">
        <div className="grid">
          {researchAreas.map((area) => (
            <article className="panel" key={area.title}>
              <h2>{area.title}</h2>
              <p>{area.text}</p>
            </article>
          ))}
        </div>
        <div className="provenance" id="results">
          Scientific result provenance is enforced: every chart will identify dataset revision, model checkpoint,
          seed, hardware, corruption configuration and a result status of planned, running, completed, validated or synthetic.
        </div>
      </section>

      <footer id="reproducibility">
        Research software and evidence are developed for independent inspection. Publication, DOI and deployment claims are withheld until authorized.
      </footer>
    </main>
  );
}
