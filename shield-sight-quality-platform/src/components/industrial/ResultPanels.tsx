import { Check, X, AlertTriangle, MinusCircle } from "lucide-react";
import { cn } from "@/lib/utils";
import {
  AnomalyScore,
  ConfidenceBar,
  FieldRow,
  Panel,
  StatusBadge,
} from "@/components/industrial/primitives";
import type { ApiInspection } from "@/types/inspection";

export function GeometryResultPanel({ inspection }: { inspection: ApiInspection }) {
  const g = inspection.branch_outputs.geometry;
  if (!g || !g.applicable) {
    return (
      <Panel title="Geometry inspection" actions={<StatusBadge status="SKIPPED" />}>
        <p className="text-xs text-muted-foreground">
          Texture category ({inspection.category}) — OpenCV/SciPy component geometry checks are
          restricted strictly to casting objects (`Casting_class1/2/3`).
        </p>
      </Panel>
    );
  }
  return (
    <Panel
      title="Geometry inspection"
      subtitle={g.calibrated ? "Calibrated on train/good" : "Uncalibrated baseline"}
      actions={<StatusBadge status={g.status} />}
    >
      {g.checks.length > 0 ? (
        <ul className="space-y-1.5">
          {g.checks.map((c) => (
            <li key={c.label} className="flex items-center justify-between gap-2 text-xs">
              <span className="flex items-center gap-1.5">
                {c.status === "PASS" ? (
                  <Check className="size-3.5 text-pass" aria-hidden />
                ) : c.status === "WARN" ? (
                  <AlertTriangle className="size-3.5 text-review" aria-hidden />
                ) : (
                  <X className="size-3.5 text-fail" aria-hidden />
                )}
                <span className={cn(c.status === "FAIL" && "text-fail")}>{c.label}</span>
              </span>
              <span className="mono text-muted-foreground">{c.detail}</span>
            </li>
          ))}
        </ul>
      ) : (
        <p className="text-xs text-muted-foreground">No geometry checks recorded.</p>
      )}
      <div className="mt-3 grid grid-cols-2 gap-x-4">
        <FieldRow label="Deviation score" value={g.score.toFixed(3)} mono />
        <FieldRow label="Latency" value={`${g.latency_ms.toFixed(1)} ms`} mono />
      </div>
    </Panel>
  );
}

export function AnomalyPanel({ inspection }: { inspection: ApiInspection }) {
  const a = inspection.branch_outputs.anomaly;
  if (!a) return null;
  return (
    <Panel
      title="Anomaly detection"
      subtitle={`${a.model_name.toUpperCase()} (${a.backend})`}
      actions={<StatusBadge status={a.status} />}
    >
      {a.loaded ? (
        <>
          <AnomalyScore score={a.score} threshold={a.threshold} status={a.status} />
          <div className="mt-3 grid grid-cols-2 gap-x-4">
            <FieldRow label="Map peak" value={a.amap_peak.toFixed(3)} mono />
            <FieldRow label="Latency" value={`${a.latency_ms.toFixed(1)} ms`} mono />
          </div>
        </>
      ) : (
        <div className="rounded-sm border border-review/30 bg-review-muted p-2.5 text-xs text-review">
          <div className="flex items-center gap-1.5 font-semibold">
            <MinusCircle className="size-3.5" /> Awaiting trained model in models/
          </div>
          <p className="mt-1 text-muted-foreground">{a.detail}</p>
        </div>
      )}
    </Panel>
  );
}

export function YoloPanel({ inspection }: { inspection: ApiInspection }) {
  const y = inspection.branch_outputs.yolo;
  if (!y) return null;
  const topBox = y.boxes[0];
  return (
    <Panel
      title="Defect segmentation"
      subtitle={`YOLO11-Seg (${y.backend})`}
      actions={<StatusBadge status={y.status} />}
    >
      {!y.loaded ? (
        <div className="rounded-sm border border-review/30 bg-review-muted p-2.5 text-xs text-review">
          <div className="flex items-center gap-1.5 font-semibold">
            <MinusCircle className="size-3.5" /> Awaiting YOLO weights in models/
          </div>
          <p className="mt-1 text-muted-foreground">{y.detail}</p>
        </div>
      ) : topBox ? (
        <div className="space-y-2.5">
          <FieldRow label="Detections" value={`${y.boxes.length} region(s)`} mono />
          <ConfidenceBar value={topBox.confidence} threshold={0.25} label="Top confidence" />
          <FieldRow label="Mask area" value={`${(y.mask_area_frac * 100).toFixed(3)}%`} mono />
          <FieldRow label="Latency" value={`${y.latency_ms.toFixed(1)} ms`} mono />
        </div>
      ) : (
        <div className="space-y-1">
          <p className="text-xs text-muted-foreground">No segmented defect regions detected.</p>
          <FieldRow label="Latency" value={`${y.latency_ms.toFixed(1)} ms`} mono />
        </div>
      )}
    </Panel>
  );
}

export function DecisionFusionPanel({ inspection }: { inspection: ApiInspection }) {
  const f = inspection.branch_outputs.fusion;
  const statuses = f?.branch_statuses ?? { geometry: "SKIPPED", anomaly: "SKIPPED", yolo: "SKIPPED" };
  return (
    <Panel title="Decision fusion" subtitle="Explainable verdict and reason codes">
      <div className="grid grid-cols-4 gap-2">
        {[
          ["Geometry", statuses.geometry],
          ["Anomaly", statuses.anomaly],
          ["YOLO-Seg", statuses.yolo],
          ["Final", inspection.verdict],
        ].map(([label, status]) => (
          <div key={label} className="rounded-sm border border-border bg-panel p-2 text-center">
            <div className="label-tech">{label}</div>
            <StatusBadge status={status as string} className="mt-1" icon={false} />
          </div>
        ))}
      </div>
      <div className="mt-3 flex flex-wrap gap-1.5">
        {inspection.reason_codes.map((code) => (
          <span
            key={code}
            className="mono rounded-sm border border-info/40 bg-info-muted px-2 py-0.5 text-[11px] font-semibold text-info"
          >
            {code}
          </span>
        ))}
      </div>
      <p className="mt-3 rounded-sm border border-border bg-panel p-3 text-sm">
        {inspection.explanation}
      </p>
    </Panel>
  );
}
