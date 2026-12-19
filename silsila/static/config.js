// Where the frontend sends API calls.
//
// Leave empty when the page is served by the backend itself (local
// `python silsila/server.py`, or the Modal app's own "/" route): calls then go
// to the same origin.
//
// For the Vercel deployment, set this to the Modal web endpoint printed by
// `modal deploy modal_app.py`, with no trailing slash, e.g.
//   window.SILSILA_API_BASE = "https://<workspace>--silsila-serve.modal.run";
window.SILSILA_API_BASE = "https://aaf9407--silsila-serve.us-east.modal.run";
