export interface FeatureSummaryItem {
  key: string;
  label: string;
  value: number | null;
}

export interface CdtAnalysisResponse {
  status: "ok" | "analiz_edilemedi";
  reason: string | null;
  reason_text: string | null;
  prob: number | null;
  threshold: number;
  band: "dusuk" | "belirsiz" | "yuksek" | null;
  band_text: string | null;
  detector_used: string;
  box: number[] | null;
  features: Record<string, number | null>;
  feature_summary: FeatureSummaryItem[];
  crop_base64: string | null;
  inference_ms: number;
  disclaimer: string;
}

export async function analyzeClockPhoto(
  baseUrl: string,
  fileUri: string,
  options: { detector?: "classic" | "auto"; tta?: boolean } = {}
): Promise<CdtAnalysisResponse> {
  const form = new FormData();
  form.append("file", {
    uri: fileUri,
    name: "clock.jpg",
    type: "image/jpeg",
  } as unknown as Blob);
  form.append("detector", options.detector ?? "classic");
  form.append("tta", String(options.tta ?? false));
  form.append("return_images", "true");

  const res = await fetch(`${baseUrl.replace(/\/$/, "")}/api/v1/analyze`, {
    method: "POST",
    body: form,
    headers: { Accept: "application/json" },
  });
  if (!res.ok) {
    throw new Error(`CDT API hatası (${res.status}): ${await res.text()}`);
  }
  return (await res.json()) as CdtAnalysisResponse;
}
