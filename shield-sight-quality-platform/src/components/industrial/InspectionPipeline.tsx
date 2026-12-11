import { Check, ChevronRight, Loader2, X } from "lucide-react";
import { cn } from "@/lib/utils";
import type { PipelineStage } from "@/types/inspection";

export const PIPELINE_STAGES: { key: string; label: string; message: string }[] = [
  { key: "capture", label: "Image capture", message: "Capturing image..." },
  { key: "preprocess", label: "Preprocessing", message: "Preprocessing and calibrating..." },
  { key: "geometry", label: "Geometry", message: "Analyzing geometry..." },
  { key: "patchcore", label: "PatchCore", message: "Running anomaly detection..." },
  { key: "yolo", label: "YOLO", message: "Running defect detector..." },
  { key: "fusion", label: "Fusion", message: "Combining inspection results..." },
  { key: "result", label: "Final result", message: "Inspection complete." },
];

export function buildStages(
  activeIndex: number,
  failedKeys: string[] = [],
): PipelineStage[] {
  return PIPELINE_STAGES.map((s, i) => {
    let status: PipelineStage["status"] = "PENDING";
    if (i < activeIndex) status = failedKeys.includes(s.key) ? "FAILED" : "COMPLETE";
    else if (i === activeIndex) status = "RUNNING";
    return { key: s.key, label: s.label, status, message: s.message };
  });
}

export function InspectionPipeline({
  stages,
  orientation = "horizontal",
}: {
  stages: PipelineStage[];
  orientation?: "horizontal" | "vertical";
}) {
  return (
    <ol
      className={cn(
        "flex gap-1",
        orientation === "horizontal" ? "flex-wrap items-stretch" : "flex-col",
      )}
    >
      {stages.map((s, i) => (
        <li key={s.key} className="flex flex-1 items-center gap-1">
          <div
            className={cn(
              "flex min-w-0 flex-1 items-center gap-2 rounded-sm border px-2.5 py-2",
              s.status === "COMPLETE" && "border-pass/40 bg-pass-muted",
              s.status === "FAILED" && "border-fail/50 bg-fail-muted",
              s.status === "RUNNING" && "border-info/50 bg-info-muted",
              s.status === "PENDING" && "border-border bg-secondary/40",
            )}
          >
            <span
              className={cn(
                "flex size-4 shrink-0 items-center justify-center rounded-full",
                s.status === "COMPLETE" && "bg-pass text-pass-foreground",
                s.status === "FAILED" && "bg-fail text-fail-foreground",
                s.status === "RUNNING" && "bg-info text-info-foreground",
                s.status === "PENDING" && "border border-border",
              )}
            >
              {s.status === "COMPLETE" && <Check className="size-3" aria-hidden />}
              {s.status === "FAILED" && <X className="size-3" aria-hidden />}
              {s.status === "RUNNING" && (
                <Loader2 className="size-3 animate-spin" aria-hidden />
              )}
            </span>
            <span
              className={cn(
                "truncate text-[11px] font-semibold tracking-wide uppercase",
                s.status === "PENDING" && "text-muted-foreground",
              )}
            >
              {s.label}
            </span>
          </div>
          {orientation === "horizontal" && i < stages.length - 1 && (
            <ChevronRight className="size-3 shrink-0 text-muted-foreground" aria-hidden />
          )}
        </li>
      ))}
    </ol>
  );
}
