export const config = {
  api: {
    bodyParser: false,
  },
};

function getRawBackendUrl() {
  const raw = process.env.VEYRA_BACKEND_URL || "";
  return raw.trim().replace(/\/+$/, "");
}

function getEndpointPath(req) {
  const url = new URL(req.url || "/", "http://localhost");
  const pathParam = req.query?.path ?? url.searchParams.get("path") ?? "";
  const normalized = Array.isArray(pathParam) ? pathParam.join("/") : String(pathParam);
  return normalized.replace(/^\/+/, "");
}

function buildTargetUrl(backendUrl, req, endpointPath) {
  const url = new URL(req.url || "/", "http://localhost");
  const forwardParams = new URLSearchParams();

  for (const [key, value] of url.searchParams.entries()) {
    if (key !== "path") {
      forwardParams.append(key, value);
    }
  }

  // Ensure query parameters populated by Vercel rewrites are preserved.
  if (req.query && typeof req.query === "object") {
    for (const [key, value] of Object.entries(req.query)) {
      if (key === "path" || forwardParams.has(key) || value == null) continue;
      if (Array.isArray(value)) {
        for (const item of value) forwardParams.append(key, String(item));
      } else {
        forwardParams.set(key, String(value));
      }
    }
  }

  const queryString = forwardParams.toString();
  const basePath = `${backendUrl}/api/${endpointPath}`;
  return queryString ? `${basePath}?${queryString}` : basePath;
}

async function readRequestBody(req) {
  if (req.method === "GET" || req.method === "HEAD") {
    return undefined;
  }

  if (Buffer.isBuffer(req.body)) {
    return req.body;
  }
  if (typeof req.body === "string") {
    return Buffer.from(req.body);
  }
  if (req.body && typeof req.body === "object" && req.readableEnded) {
    return Buffer.from(JSON.stringify(req.body));
  }

  const chunks = [];
  for await (const chunk of req) {
    chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
  }
  return chunks.length > 0 ? Buffer.concat(chunks) : undefined;
}

export default async function handler(req, res) {
  const backendUrl = getRawBackendUrl();
  const endpointPath = getEndpointPath(req);

  if (!backendUrl) {
    const message =
      "VEYRA_BACKEND_URL is not configured in Vercel environment variables. " +
      "Deploy the Python ML backend (Docker/Render/Hugging Face Spaces) and set VEYRA_BACKEND_URL in Vercel Dashboard.";

    if (endpointPath === "status") {
      return res.status(503).json({
        enrolled: false,
        status: "backend_unconfigured",
        error: message,
      });
    }

    return res.status(503).json({
      success: false,
      status: "backend_unconfigured",
      error: message,
      message,
    });
  }

  let parsedBackend;
  try {
    parsedBackend = new URL(backendUrl);
  } catch {
    return res.status(500).json({
      success: false,
      status: "invalid_backend_url",
      error: "VEYRA_BACKEND_URL must be a valid http(s) URL.",
    });
  }

  if (!["http:", "https:"].includes(parsedBackend.protocol)) {
    return res.status(500).json({
      success: false,
      status: "invalid_backend_url",
      error: "VEYRA_BACKEND_URL must use http:// or https://.",
    });
  }

  const targetUrl = buildTargetUrl(backendUrl, req, endpointPath);
  const forwardHeaders = {};

  if (req.headers["content-type"]) {
    forwardHeaders["content-type"] = req.headers["content-type"];
  }
  if (req.headers.accept) {
    forwardHeaders.accept = req.headers.accept;
  }
  if (process.env.VEYRA_BACKEND_TOKEN) {
    forwardHeaders["x-veyra-token"] = process.env.VEYRA_BACKEND_TOKEN;
  }

  try {
    const body = await readRequestBody(req);
    const upstream = await fetch(targetUrl, {
      method: req.method,
      headers: forwardHeaders,
      body,
      signal: AbortSignal.timeout(55000),
    });

    const contentType = upstream.headers.get("content-type");
    if (contentType) {
      res.setHeader("Content-Type", contentType);
    }

    const cacheControl = upstream.headers.get("cache-control");
    if (cacheControl) {
      res.setHeader("Cache-Control", cacheControl);
    }

    const arrayBuffer = await upstream.arrayBuffer();
    return res.status(upstream.status).send(Buffer.from(arrayBuffer));
  } catch (err) {
    const isTimeout = err?.name === "TimeoutError" || err?.name === "AbortError";
    const statusCode = isTimeout ? 504 : 502;
    const errorMessage = isTimeout
      ? "ML backend timed out while processing audio. If the backend is waking up from cold sleep, please retry in a few seconds."
      : `Could not reach ML backend: ${err?.message || "Connection failed"}`;

    return res.status(statusCode).json({
      success: false,
      status: isTimeout ? "backend_timeout" : "backend_unreachable",
      error: errorMessage,
      message: errorMessage,
    });
  }
}
