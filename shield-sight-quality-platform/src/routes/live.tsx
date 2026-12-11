import { useRef, useState } from "react";
import { createFileRoute, useNavigate } from "@tanstack/react-router";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Camera, ImagePlus, Play, RotateCcw, Sparkles, Upload } from "lucide-react";
import { toast } from "sonner";
import { AppShell } from "@/components/layout/AppShell";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import {
  FieldRow,
  OutcomeBanner,
  Panel,
  StatusBadge,
} from "@/components/industrial/primitives";
import {
  ImageViewer,
  InspectionOverlays,
  defaultOverlays,
} from "@/components/industrial/ImageViewer";
import {
  InspectionPipeline,
  buildStages,
} from "@/components/industrial/InspectionPipeline";
import {
  AnomalyPanel,
  DecisionFusionPanel,
  GeometryResultPanel,
  YoloPanel,
} from "@/components/industrial/ResultPanels";
import { useSession } from "@/lib/session";
import { api } from "@/services/api";
import type { ApiInspection, ValSampleItem } from "@/types/inspection";

export const Route = createFileRoute("/live")({
  component: LiveInspectionPage,
});

type ViewLayer = "overlay" | "heatmap" | "mask" | "original";

function LiveInspectionPage() {
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const { user } = useSession();

  const { data: categories } = useQuery({
    queryKey: ["categories"],
    queryFn: api.getCategories,
  });
  const [category, setCategory] = useState("Casting_class1");
  const [preferredModel, setPreferredModel] = useState("auto");
  const [batchId, setBatchId] = useState("BATCH-2026-01");

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [selectedSample, setSelectedSample] = useState<ValSampleItem | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string>("");
  const [layer, setLayer] = useState<ViewLayer>("overlay");

  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<ApiInspection | null>(null);
  const [cameraOpen, setCameraOpen] = useState(false);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  const { data: samples } = useQuery({
    queryKey: ["samples", category === "auto" ? "ALL" : category],
    queryFn: () => api.getSamples(category === "auto" ? undefined : category),
  });

  const handleFile = (f: File) => {
    setSelectedFile(f);
    setSelectedSample(null);
    setResult(null);
    setPreviewUrl(URL.createObjectURL(f));
  };

  const handlePickSample = (sample: ValSampleItem) => {
    setSelectedFile(null);
    setSelectedSample(sample);
    setResult(null);
    setPreviewUrl(sample.preview_url);
    if (category === "auto") {
      setCategory(sample.category);
    }
  };

  const openWebcam = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true });
      streamRef.current = stream;
      setCameraOpen(true);
      setTimeout(() => {
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          void videoRef.current.play();
        }
      }, 60);
    } catch (err) {
      toast.error("Camera unavailable", {
        description: err instanceof Error ? err.message : "Could not access webcam.",
      });
    }
  };

  const stopWebcam = () => {
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    setCameraOpen(false);
  };

  const captureWebcam = () => {
    const video = videoRef.current;
    if (!video) return;
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth || 1024;
    canvas.height = video.videoHeight || 768;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    canvas.toBlob((blob) => {
      if (!blob) return;
      const f = new File([blob], `camera-capture-${Date.now()}.png`, { type: "image/png" });
      handleFile(f);
      stopWebcam();
      toast.success("Frame captured");
    }, "image/png");
  };

  const runInspection = async () => {
    if (!selectedFile && !selectedSample) {
      toast.error("Select or upload an image first");
      return;
    }
    setRunning(true);
    try {
      const fd = new FormData();
      fd.append("category", category);
      if (preferredModel !== "auto") fd.append("preferred_model", preferredModel);
      fd.append("camera", selectedFile ? "Upload / Camera" : "HSS-IAD Val Sample");
      fd.append("operator", user?.name ?? "Inspector");
      fd.append("batch_id", batchId);
      if (selectedFile) {
        fd.append("file", selectedFile);
      } else if (selectedSample) {
        fd.append("sample_path", selectedSample.image_path);
      }
      const res = await api.inspectImage(fd);
      setResult(res);
      setLayer("overlay");
      void queryClient.invalidateQueries({ queryKey: ["dashboard"] });
      void queryClient.invalidateQueries({ queryKey: ["inspections"] });
      void queryClient.invalidateQueries({ queryKey: ["review-queue"] });
      toast.success(`Inspection complete: ${res.verdict}`);
    } catch (err) {
      toast.error("Inspection failed", {
        description: err instanceof Error ? err.message : "Unknown backend error",
      });
    } finally {
      setRunning(false);
    }
  };

  const submitQuickReview = async (decision: "NORMAL" | "ANOMALOUS") => {
    if (!result) return;
    try {
      await api.submitReview(
        result.id,
        decision,
        `Quick verification from Live Inspection (${decision})`,
        user?.name ?? "Inspector",
      );
      const updated = await api.getInspection(result.id);
      setResult(updated);
      void queryClient.invalidateQueries({ queryKey: ["review-queue"] });
      toast.success(`Review logged (${decision}) — original AI verdict preserved`);
    } catch (err) {
      toast.error("Review failed", {
        description: err instanceof Error ? err.message : "Failed to save review",
      });
    }
  };

  const activeImageSrc = result
    ? (layer === "heatmap" && result.heatmap_url) ||
      (layer === "mask" && result.mask_url) ||
      (layer === "overlay" && result.overlay_url) ||
      result.image_url
    : previewUrl;

  const failedKeys =
    result && result.verdict !== "NORMAL"
      ? [
          ...(result.branch_outputs.geometry?.status === "FAIL" ? ["geometry"] : []),
          ...(result.branch_outputs.anomaly?.status === "FAIL" ? ["patchcore"] : []),
          ...(result.branch_outputs.yolo?.status === "FAIL" ? ["yolo"] : []),
          ...(result.verdict === "ANOMALOUS" ? ["fusion", "result"] : []),
        ]
      : [];

  return (
    <AppShell
      title="Live Inspection Station"
      subtitle="Upload part image, capture from camera, or test on HSS-IAD validation samples"
      actions={
        <div className="flex flex-wrap items-end gap-2">
          <div>
            <Label className="label-tech">Category</Label>
            <Select value={category} onValueChange={setCategory}>
              <SelectTrigger className="mt-1 h-8 w-48">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="auto">Auto-detect (kNN)</SelectItem>
                {(categories ?? []).map((c) => (
                  <SelectItem key={c.id} value={c.id}>
                    {c.id} ({c.kind})
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
          <div>
            <Label className="label-tech">Anomaly Model</Label>
            <Select value={preferredModel} onValueChange={setPreferredModel}>
              <SelectTrigger className="mt-1 h-8 w-36">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="auto">Config default</SelectItem>
                <SelectItem value="patchcore">PatchCore</SelectItem>
                <SelectItem value="efficientad">EfficientAD</SelectItem>
                <SelectItem value="dinomaly">Dinomaly</SelectItem>
                <SelectItem value="uniad">UniAD</SelectItem>
              </SelectContent>
            </Select>
          </div>
          <div>
            <Label className="label-tech">Batch</Label>
            <Input
              className="mt-1 h-8 w-32"
              value={batchId}
              onChange={(e) => setBatchId(e.target.value)}
            />
          </div>
          <Button
            onClick={() => void runInspection()}
            disabled={running || (!selectedFile && !selectedSample)}
            className="gap-1.5"
          >
            <Play className="size-3.5" /> {running ? "Running..." : "Inspect Image"}
          </Button>
          <Button
            variant="ghost"
            onClick={() => {
              setSelectedFile(null);
              setSelectedSample(null);
              setPreviewUrl("");
              setResult(null);
            }}
            className="gap-1.5"
          >
            <RotateCcw className="size-3.5" /> Clear
          </Button>
        </div>
      }
    >
      <div className="grid gap-3 xl:grid-cols-[minmax(0,2fr)_minmax(340px,1fr)]">
        <div className="space-y-3">
          {/* Upload + Camera + Sample Dropzone */}
          <Panel
            title="Image Input & Visualization"
            subtitle={result ? `${result.id} · ${result.category}` : "Drag & drop image or choose a val sample"}
            actions={
              <div className="flex flex-wrap gap-1.5">
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/*"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) handleFile(f);
                  }}
                />
                <Button
                  size="sm"
                  variant="outline"
                  className="gap-1.5"
                  onClick={() => fileInputRef.current?.click()}
                >
                  <Upload className="size-3.5" /> Upload Image
                </Button>
                <Button
                  size="sm"
                  variant="outline"
                  className="gap-1.5"
                  onClick={() => (cameraOpen ? stopWebcam() : void openWebcam())}
                >
                  <Camera className="size-3.5" /> {cameraOpen ? "Close Camera" : "Camera"}
                </Button>
              </div>
            }
          >
            {cameraOpen && (
              <div className="mb-3 rounded-md border border-info/40 bg-panel p-3">
                <video ref={videoRef} className="max-h-72 w-full rounded object-contain" muted />
                <div className="mt-2 flex justify-end gap-2">
                  <Button size="sm" onClick={captureWebcam}>
                    Capture Frame
                  </Button>
                  <Button size="sm" variant="ghost" onClick={stopWebcam}>
                    Cancel
                  </Button>
                </div>
              </div>
            )}

            {result && (
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                <Tabs value={layer} onValueChange={(v) => setLayer(v as ViewLayer)}>
                  <TabsList>
                    <TabsTrigger value="overlay">Combined Overlay</TabsTrigger>
                    <TabsTrigger value="heatmap" disabled={!result.heatmap_url}>
                      Anomaly Heatmap
                    </TabsTrigger>
                    <TabsTrigger value="mask" disabled={!result.mask_url}>
                      Defect Mask
                    </TabsTrigger>
                    <TabsTrigger value="original">Original</TabsTrigger>
                  </TabsList>
                </Tabs>
                <span className="mono text-xs text-muted-foreground">
                  {result.latency_ms.toFixed(1)} ms
                </span>
              </div>
            )}

            {activeImageSrc ? (
              <ImageViewer
                src={activeImageSrc}
                alt="Inspection canvas"
                className="aspect-[16/10] w-full"
                priority
              >
                {result && layer === "overlay" && (
                  <InspectionOverlays inspection={result} overlays={defaultOverlays} />
                )}
              </ImageViewer>
            ) : (
              <div
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => {
                  e.preventDefault();
                  const f = e.dataTransfer.files?.[0];
                  if (f) handleFile(f);
                }}
                onClick={() => fileInputRef.current?.click()}
                className="flex aspect-[16/10] w-full cursor-pointer flex-col items-center justify-center rounded-md border-2 border-dashed border-border bg-panel p-6 text-center transition-colors hover:border-info/60"
              >
                <ImagePlus className="size-10 text-muted-foreground" />
                <p className="mt-3 text-sm font-medium">
                  Drop an industrial part or surface image here, or click to browse
                </p>
                <p className="mt-1 text-xs text-muted-foreground">
                  Supports PNG, JPG, BMP, TIFF — or pick a validation sample below
                </p>
              </div>
            )}

            <div className="mt-3">
              <InspectionPipeline
                stages={buildStages(running ? 3 : result ? 7 : -1, failedKeys)}
              />
            </div>
          </Panel>

          {/* Val Sample Picker */}
          <Panel
            title="HSS-IAD Validation Samples (split == val)"
            subtitle="One-click test without touching the locked test split"
          >
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 md:grid-cols-6">
              {(samples ?? []).slice(0, 12).map((s) => (
                <button
                  key={s.image_path}
                  onClick={() => handlePickSample(s)}
                  className={`group overflow-hidden rounded-sm border text-left transition-colors ${
                    selectedSample?.image_path === s.image_path
                      ? "border-info bg-info-muted"
                      : "border-border bg-panel hover:border-info/50"
                  }`}
                >
                  <img
                    src={s.preview_url}
                    alt={s.filename}
                    loading="lazy"
                    className="h-20 w-full object-cover"
                  />
                  <div className="p-1.5">
                    <div className="flex items-center justify-between gap-1">
                      <span className="truncate text-[10px] font-semibold">{s.category}</span>
                      <StatusBadge
                        status={s.label === "defective" ? "ANOMALOUS" : "NORMAL"}
                        icon={false}
                        className="px-1 py-0 text-[9px]"
                      />
                    </div>
                    <div className="mono truncate text-[9px] text-muted-foreground">
                      {s.filename}
                    </div>
                  </div>
                </button>
              ))}
            </div>
          </Panel>
        </div>

        {/* Right Side: Verdict & Per-Branch Outputs */}
        <div className="space-y-3">
          {result ? (
            <>
              <Panel
                title="Inspection Verdict"
                actions={
                  <Button
                    size="sm"
                    variant="ghost"
                    onClick={() =>
                      void navigate({ to: "/history/$id", params: { id: result.id } })
                    }
                  >
                    Full record
                  </Button>
                }
              >
                <OutcomeBanner outcome={result.verdict} headline={result.explanation} />
                <div className="mt-3">
                  <FieldRow label="Category" value={`${result.category} (${result.kind})`} mono />
                  <FieldRow label="Combined score" value={result.score.toFixed(4)} mono />
                  <FieldRow label="AI Verdict" value={<StatusBadge status={result.ai_verdict} />} />
                  <FieldRow label="Review Status" value={result.review_status} mono />
                </div>
                <div className="mt-3 flex gap-2">
                  <Button
                    size="sm"
                    variant="outline"
                    className="flex-1"
                    onClick={() => void submitQuickReview("NORMAL")}
                  >
                    Confirm Normal
                  </Button>
                  <Button
                    size="sm"
                    variant="outline"
                    className="flex-1"
                    onClick={() => void submitQuickReview("ANOMALOUS")}
                  >
                    Flag Anomalous
                  </Button>
                </div>
              </Panel>
              <DecisionFusionPanel inspection={result} />
              <GeometryResultPanel inspection={result} />
              <AnomalyPanel inspection={result} />
              <YoloPanel inspection={result} />
            </>
          ) : (
            <Panel title="Ready to Inspect">
              <div className="space-y-2 text-xs text-muted-foreground">
                <p className="flex items-center gap-1.5 font-medium text-foreground">
                  <Sparkles className="size-3.5 text-info" /> Pipeline Order
                </p>
                <p>1. Image upload / camera / HSS-IAD `val` sample</p>
                <p>2. OpenCV/SciPy Geometry (strictly `Casting_class1/2/3` only)</p>
                <p>3. Unsupervised Anomaly (`models/` drop-in weights)</p>
                <p>4. YOLO11-Seg Defect Localization (`models/` drop-in weights)</p>
                <p>5. Rule-based Decision Fusion + Reason Codes</p>
              </div>
            </Panel>
          )}
        </div>
      </div>
    </AppShell>
  );
}
