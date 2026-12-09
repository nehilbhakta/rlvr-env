import { ImageResponse } from "next/og";

export const runtime = "edge";

export const alt = "RLVR Demo — tiny model 7/20, baseline 2/20, oracle 20/20";
export const size = {
  width: 1200,
  height: 630,
};
export const contentType = "image/png";

export default async function Image() {
  return new ImageResponse(
    (
      <div
        style={{
          display: "flex",
          flexDirection: "column",
          justifyContent: "space-between",
          width: "100%",
          height: "100%",
          padding: "64px 72px",
          backgroundColor: "#f7f9fc",
          color: "#0f1b2d",
          fontFamily: "system-ui, sans-serif",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: "16px" }}>
          <div
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              width: "56px",
              height: "56px",
              borderRadius: "14px",
              backgroundColor: "#2563eb",
              color: "#ffffff",
              fontSize: "32px",
              fontWeight: 800,
            }}
          >
            ✓
          </div>
          <div style={{ fontSize: "34px", fontWeight: 800, letterSpacing: "-0.02em" }}>
            RLVR Demo
          </div>
          <div style={{ marginLeft: "auto", fontSize: "24px", color: "#5b6b82" }}>
            Verifiable rewards · no model judgement
          </div>
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: "20px" }}>
          <div
            style={{
              fontSize: "64px",
              fontWeight: 800,
              lineHeight: 1.08,
              letterSpacing: "-0.02em",
            }}
          >
            Can a tiny model learn from verifiable rewards?
          </div>
          <div style={{ fontSize: "28px", color: "#5b6b82", lineHeight: 1.4 }}>
            20 tasks — 10 code checked by hidden unit tests, 10 math checked by
            exact answer. Reward is 1.0 iff the verifier passes, else 0.0.
          </div>
        </div>

        <div style={{ display: "flex", gap: "24px" }}>
          <div
            style={{
              display: "flex",
              flexDirection: "column",
              flex: 1,
              padding: "24px 28px",
              borderRadius: "16px",
              backgroundColor: "#ffffff",
              border: "2px solid #dce3ec",
            }}
          >
            <div style={{ fontSize: "22px", color: "#5b6b82" }}>Baseline</div>
            <div style={{ fontSize: "52px", fontWeight: 800 }}>2/20</div>
          </div>
          <div
            style={{
              display: "flex",
              flexDirection: "column",
              flex: 1,
              padding: "24px 28px",
              borderRadius: "16px",
              backgroundColor: "#2563eb",
              color: "#ffffff",
            }}
          >
            <div style={{ fontSize: "22px", opacity: 0.85 }}>Tiny model · 299K params</div>
            <div style={{ fontSize: "52px", fontWeight: 800 }}>7/20</div>
          </div>
          <div
            style={{
              display: "flex",
              flexDirection: "column",
              flex: 1,
              padding: "24px 28px",
              borderRadius: "16px",
              backgroundColor: "#ffffff",
              border: "2px solid #dce3ec",
            }}
          >
            <div style={{ fontSize: "22px", color: "#5b6b82" }}>Oracle</div>
            <div style={{ fontSize: "52px", fontWeight: 800 }}>20/20</div>
          </div>
        </div>
      </div>
    ),
    {
      ...size,
    }
  );
}
