const resumeEl = document.getElementById("resume");
const jobEl = document.getElementById("job");
const matchBtn = document.getElementById("matchBtn");
const errorEl = document.getElementById("error");
const loadingEl = document.getElementById("loading");
const resultEl = document.getElementById("result");
const scoreValueEl = document.getElementById("scoreValue");
const labelValueEl = document.getElementById("labelValue");
const explanationValueEl = document.getElementById("explanationValue");

async function callMatchApi() {
  const resume_text = resumeEl.value.trim();
  const job_description = jobEl.value.trim();

  errorEl.classList.add("hidden");
  resultEl.classList.add("hidden");

  if (!resume_text || !job_description) {
    errorEl.textContent = "Please paste both resume and job description.";
    errorEl.classList.remove("hidden");
    return;
  }

  loadingEl.classList.remove("hidden");
  matchBtn.disabled = true;
  matchBtn.style.opacity = "0.6";

  try {
    const response = await fetch("/api/match", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ resume_text, job_description }),
    });

    if (!response.ok) {
      throw new Error("Request failed with status " + response.status);
    }

    const data = await response.json();

    if (typeof data.score === "number") {
      scoreValueEl.textContent = data.score.toFixed(2);
    } else {
      scoreValueEl.textContent = "0.00";
    }

    labelValueEl.textContent = data.label ?? "-";
    explanationValueEl.textContent = data.explanation ?? "";

    resultEl.classList.remove("hidden");
  } catch (err) {
    console.error(err);
    errorEl.textContent =
      "Something went wrong while calling the API. Check the backend logs.";
    errorEl.classList.remove("hidden");
  } finally {
    loadingEl.classList.add("hidden");
    matchBtn.disabled = false;
    matchBtn.style.opacity = "1";
  }
}

matchBtn.addEventListener("click", () => {
  callMatchApi();
});

[resumeEl, jobEl].forEach((el) => {
  el.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
      callMatchApi();
    }
  });
});
