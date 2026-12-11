import { useRef, useState } from "react";
import { Maximize2, Minus, Move, Plus, RotateCcw } from "lucide-react";
import { cn } from "@/lib/utils";
import { Button } from "@/components/ui/button";
import type { ApiInspection } from "@/types/inspection";

export interface OverlayToggles {
  yolo: boolean;
  geometry: boolean;
}

export const defaultOverlays: OverlayToggles = {
  yolo: true,
  geometry: true,
};

function pct(n: number) {
  return `${n * 100}%`;
}

export function InspectionOverlays({
  inspection,
  overlays,
}: {
  inspection: ApiInspection;
  overlays: OverlayToggles;
}) {
  const geoFailed = inspection.branch_outputs.geometry?.failed_regions ?? [];
  const yoloBoxes = inspection.branch_outputs.yolo?.boxes ?? [];

  return (
    <div className="pointer-events-none absolute inset-0">
      {overlays.geometry &&
        geoFailed.map((r, i) => (
          <div
            key={`gf-${i}`}
            className="absolute border-2 border-dashed border-fail"
            style={{ left: pct(r.x), top: pct(r.y), width: pct(r.w), height: pct(r.h) }}
          >
            <span className="absolute -top-5 left-0 bg-fail px-1 text-[10px] font-bold text-fail-foreground">
              GEOMETRY OUT OF TOL
            </span>
          </div>
        ))}

      {overlays.yolo &&
        yoloBoxes.map((b, i) => (
          <div
            key={`yb-${i}`}
            className={cn(
              "absolute border-2",
              b.confidence >= 0.5 ? "border-fail" : "border-review",
            )}
            style={{
              left: pct(b.bbox.x),
              top: pct(b.bbox.y),
              width: pct(b.bbox.w),
              height: pct(b.bbox.h),
            }}
          >
            <span
              className={cn(
                "mono absolute -top-5 left-0 px-1 text-[10px] font-bold whitespace-nowrap",
                b.confidence >= 0.5
                  ? "bg-fail text-fail-foreground"
                  : "bg-review text-review-foreground",
              )}
            >
              {b.defect_class.toUpperCase()} {(b.confidence * 100).toFixed(1)}%
            </span>
          </div>
        ))}
    </div>
  );
}

export function ImageViewer({
  src,
  alt,
  children,
  toolbar,
  className,
  priority = false,
}: {
  src: string;
  alt: string;
  children?: React.ReactNode;
  toolbar?: React.ReactNode;
  className?: string;
  priority?: boolean;
}) {
  const [zoom, setZoom] = useState(1);
  const [offset, setOffset] = useState({ x: 0, y: 0 });
  const dragging = useRef<{ x: number; y: number } | null>(null);

  return (
    <div className={cn("relative overflow-hidden rounded-md border border-border bg-panel", className)}>
      <div className="absolute inset-0 panel-grid" aria-hidden />
      <div
        className="relative size-full cursor-grab overflow-hidden active:cursor-grabbing"
        onPointerDown={(e) => {
          dragging.current = { x: e.clientX - offset.x, y: e.clientY - offset.y };
          e.currentTarget.setPointerCapture(e.pointerId);
        }}
        onPointerMove={(e) => {
          if (!dragging.current) return;
          setOffset({ x: e.clientX - dragging.current.x, y: e.clientY - dragging.current.y });
        }}
        onPointerUp={() => {
          dragging.current = null;
        }}
      >
        <div
          className="relative size-full origin-center transition-transform duration-150"
          style={{ transform: `translate(${offset.x}px, ${offset.y}px) scale(${zoom})` }}
        >
          <img
            src={src}
            alt={alt}
            {...(priority ? {} : { loading: "lazy" as const })}
            className="size-full object-contain select-none"
            draggable={false}
          />
          {children}
        </div>
      </div>

      <div className="absolute top-2 right-2 flex items-center gap-1 rounded-sm border border-border bg-background/85 p-1 backdrop-blur-sm">
        <Button
          size="icon"
          variant="ghost"
          className="size-7"
          onClick={() => setZoom((z) => Math.min(4, z + 0.25))}
          aria-label="Zoom in"
        >
          <Plus className="size-4" />
        </Button>
        <Button
          size="icon"
          variant="ghost"
          className="size-7"
          onClick={() => setZoom((z) => Math.max(0.5, z - 0.25))}
          aria-label="Zoom out"
        >
          <Minus className="size-4" />
        </Button>
        <Button
          size="icon"
          variant="ghost"
          className="size-7"
          onClick={() => {
            setZoom(1);
            setOffset({ x: 0, y: 0 });
          }}
          aria-label="Fit image"
        >
          <Maximize2 className="size-4" />
        </Button>
        <Button
          size="icon"
          variant="ghost"
          className="size-7"
          onClick={() => setOffset({ x: 0, y: 0 })}
          aria-label="Reset pan"
        >
          <RotateCcw className="size-4" />
        </Button>
        <span className="mono px-1 text-[11px] text-muted-foreground">
          {(zoom * 100).toFixed(0)}%
        </span>
      </div>

      <div className="absolute bottom-2 left-2 flex items-center gap-2">
        <span className="mono inline-flex items-center gap-1 rounded-sm border border-border bg-background/85 px-1.5 py-0.5 text-[10px] text-muted-foreground">
          <Move className="size-3" /> drag to pan
        </span>
        {toolbar}
      </div>
    </div>
  );
}
