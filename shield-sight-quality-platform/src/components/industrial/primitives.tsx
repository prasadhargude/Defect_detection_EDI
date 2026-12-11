import type { ReactNode } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  CircleDashed,
  Info,
  XCircle,
} from "lucide-react";
import { cn } from "@/lib/utils";
import type { InspectionOutcome, Severity, StageStatus } from "@/types/inspection";

type Tone = "pass" | "fail" | "review" | "info" | "idle";

const toneClass: Record<Tone, string> = {
  pass: "border-pass/40 bg-pass-muted text-pass",
  fail: "border-fail/40 bg-fail-muted text-fail",
  review: "border-review/40 bg-review-muted text-review",
  info: "border-info/40 bg-info-muted text-info",
  idle: "border-border bg-secondary text-muted-foreground",
};

const toneDot: Record<Tone, string> = {
  pass: "bg-pass",
  fail: "bg-fail",
  review: "bg-review",
  info: "bg-info",
  idle: "bg-idle",
};

export function toneFor(status: string): Tone {
  switch (status) {
    case "PASS":
    case "OK":
    case "ACTIVE":
    case "CONNECTED":
    case "COMPLETE":
    case "NONE":
    case "NORMAL":
      return "pass";
    case "FAIL":
    case "DOWN":
    case "FAILED":
    case "DISCONNECTED":
    case "CRITICAL":
    case "ANOMALOUS":
      return "fail";
    case "REVIEW":
    case "WARN":
    case "REVIEW_REQUIRED":
    case "STAGED":
    case "DRAFT":
    case "HIGH":
    case "PENDING":
      return "review";
    case "RUNNING":
    case "INFO":
      return "info";
    default:
      return "idle";
  }
}

const iconFor: Record<Tone, typeof CheckCircle2> = {
  pass: CheckCircle2,
  fail: XCircle,
  review: AlertTriangle,
  info: Info,
  idle: CircleDashed,
};

export function StatusBadge({
  status,
  label,
  className,
  icon = true,
}: {
  status: string;
  label?: string;
  className?: string;
  icon?: boolean;
}) {
  const tone = toneFor(status);
  const Icon = iconFor[tone];
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1.5 rounded-sm border px-2 py-0.5 text-[11px] font-semibold tracking-wide uppercase",
        toneClass[tone],
        className,
      )}
    >
      {icon && <Icon className="size-3.5" aria-hidden />}
      {label ?? status.replace(/_/g, " ")}
    </span>
  );
}

export function StatusDot({
  status,
  label,
  className,
}: {
  status: string;
  label: string;
  className?: string;
}) {
  const tone = toneFor(status);
  return (
    <span className={cn("inline-flex items-center gap-2 text-xs", className)}>
      <span className={cn("size-2 rounded-full", toneDot[tone])} aria-hidden />
      <span className="font-medium tracking-wide text-foreground/80 uppercase">{label}</span>
    </span>
  );
}

export function DefectBadge({ name, severity }: { name: string; severity?: Severity }) {
  return (
    <span className="inline-flex items-center gap-1.5 rounded-sm border border-border bg-secondary px-2 py-0.5 text-[11px] font-semibold tracking-wide uppercase">
      {name}
      {severity && <span className="mono text-[10px] text-muted-foreground">{severity}</span>}
    </span>
  );
}

export function ConfidenceBar({
  value,
  threshold,
  label = "Confidence",
}: {
  value: number;
  threshold?: number;
  label?: string;
}) {
  const pct = Math.round(value * 1000) / 10;
  const tone: Tone =
    threshold === undefined ? "info" : value >= threshold ? "pass" : "review";
  return (
    <div className="space-y-1">
      <div className="flex items-baseline justify-between">
        <span className="label-tech">{label}</span>
        <span className="mono text-sm font-semibold">{pct.toFixed(1)}%</span>
      </div>
      <div className="relative h-1.5 w-full overflow-hidden rounded-sm bg-secondary">
        <div
          className={cn("h-full rounded-sm", toneDot[tone])}
          style={{ width: `${Math.min(100, pct)}%` }}
        />
        {threshold !== undefined && (
          <div
            className="absolute inset-y-0 w-px bg-foreground/60"
            style={{ left: `${threshold * 100}%` }}
          />
        )}
      </div>
    </div>
  );
}

export function AnomalyScore({
  score,
  threshold,
  status,
}: {
  score: number;
  threshold: number;
  status: StageStatus;
}) {
  return (
    <div className="space-y-2">
      <div className="flex items-end justify-between">
        <div>
          <div className="label-tech">Anomaly score</div>
          <div className="mono text-2xl leading-tight font-semibold">{score.toFixed(2)}</div>
        </div>
        <div className="text-right">
          <div className="label-tech">Threshold</div>
          <div className="mono text-sm">{threshold.toFixed(2)}</div>
        </div>
      </div>
      <div className="relative h-2 w-full overflow-hidden rounded-sm bg-secondary">
        <div
          className={cn("h-full", toneDot[toneFor(status)])}
          style={{ width: `${Math.min(100, score * 100)}%` }}
        />
        <div
          className="absolute inset-y-0 w-0.5 bg-foreground/70"
          style={{ left: `${threshold * 100}%` }}
        />
      </div>
      <StatusBadge status={status} />
    </div>
  );
}

export function Panel({
  title,
  subtitle,
  actions,
  children,
  className,
  bodyClassName,
}: {
  title?: ReactNode;
  subtitle?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
  className?: string;
  bodyClassName?: string;
}) {
  return (
    <section
      className={cn("rounded-md border border-border bg-card", className)}
      aria-label={typeof title === "string" ? title : undefined}
    >
      {(title || actions) && (
        <header className="flex items-center justify-between gap-3 border-b border-border px-4 py-2.5">
          <div className="min-w-0">
            {title && (
              <h2 className="truncate text-[13px] font-semibold tracking-wide uppercase">
                {title}
              </h2>
            )}
            {subtitle && (
              <p className="truncate text-xs text-muted-foreground">{subtitle}</p>
            )}
          </div>
          {actions && <div className="flex shrink-0 items-center gap-2">{actions}</div>}
        </header>
      )}
      <div className={cn("p-4", bodyClassName)}>{children}</div>
    </section>
  );
}

export function KpiCard({
  label,
  value,
  unit,
  tone = "idle",
  hint,
}: {
  label: string;
  value: string | number;
  unit?: string;
  tone?: Tone;
  hint?: string;
}) {
  return (
    <div className="rounded-md border border-border bg-card p-3">
      <div className="flex items-center gap-2">
        <span className={cn("size-1.5 rounded-full", toneDot[tone])} aria-hidden />
        <span className="label-tech">{label}</span>
      </div>
      <div className="mt-2 flex items-baseline gap-1">
        <span
          className={cn(
            "mono text-2xl font-semibold",
            tone === "pass" && "text-pass",
            tone === "fail" && "text-fail",
            tone === "review" && "text-review",
          )}
        >
          {value}
        </span>
        {unit && <span className="text-xs text-muted-foreground">{unit}</span>}
      </div>
      {hint && <p className="mt-1 text-[11px] text-muted-foreground">{hint}</p>}
    </div>
  );
}

export function FieldRow({
  label,
  value,
  mono = false,
}: {
  label: string;
  value: ReactNode;
  mono?: boolean;
}) {
  return (
    <div className="flex items-center justify-between gap-3 border-b border-border/60 py-1.5 last:border-0">
      <span className="label-tech">{label}</span>
      <span className={cn("text-right text-sm", mono && "mono")}>{value}</span>
    </div>
  );
}

export function OutcomeBanner({
  outcome,
  headline,
  detail,
}: {
  outcome: InspectionOutcome;
  headline?: string;
  detail?: string;
}) {
  const tone = toneFor(outcome);
  const Icon = iconFor[tone];
  return (
    <div
      className={cn(
        "flex items-center gap-4 rounded-md border p-4",
        tone === "pass" && "border-pass/50 bg-pass-muted",
        tone === "fail" && "border-fail/50 bg-fail-muted",
        tone === "review" && "border-review/50 bg-review-muted",
      )}
      role="status"
    >
      <Icon
        className={cn(
          "size-10 shrink-0",
          tone === "pass" && "text-pass",
          tone === "fail" && "text-fail",
          tone === "review" && "text-review",
        )}
        aria-hidden
      />
      <div className="min-w-0">
        <div
          className={cn(
            "text-3xl leading-none font-bold tracking-tight",
            tone === "pass" && "text-pass",
            tone === "fail" && "text-fail",
            tone === "review" && "text-review",
          )}
        >
          {outcome === "REVIEW" ? "REVIEW REQUIRED" : outcome}
        </div>
        {headline && <div className="mt-1 text-sm font-medium">{headline}</div>}
        {detail && <p className="mt-1 text-xs text-muted-foreground">{detail}</p>}
      </div>
    </div>
  );
}

export function DemoDataNotice({ className }: { className?: string }) {
  return (
    <p
      className={cn(
        "inline-flex items-center gap-1.5 rounded-sm border border-info/30 bg-info-muted px-2 py-0.5 text-[11px] text-info",
        className,
      )}
    >
      <Info className="size-3" aria-hidden /> HSS-IAD Live FastAPI Backend
    </p>
  );
}
