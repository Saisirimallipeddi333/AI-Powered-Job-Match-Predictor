import http from "k6/http";
import { check, sleep } from "k6";

const BASE_URL = "http://127.0.0.1:8000"; // change to your API Gateway URL when deployed

export let options = {
  stages: [
    { duration: "10s", target: 50 },
    { duration: "20s", target: 200 },
    { duration: "10s", target: 0 },
  ],
};

const SAMPLE_RESUME =
  "Python backend engineer with FastAPI, AWS Lambda, and vector database experience.";
const SAMPLE_JD =
  "We are looking for a backend engineer with Python, FastAPI, LangChain, and Pinecone skills.";



export default function () {
  const payload = JSON.stringify({
    resume_text: SAMPLE_RESUME,
    job_description: SAMPLE_JD,
  });

  const headers = { "Content-Type": "application/json" };

  const res = http.post(`${BASE_URL}/api/match`, payload, { headers });

  check(res, { "status is 200": (r) => r.status === 200 });

  sleep(0.2);
}
