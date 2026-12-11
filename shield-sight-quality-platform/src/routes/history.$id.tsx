import { useState } from "react";
import { createFileRoute, Link } from "@tanstack/react-router";
import { useQuery } from "@tanstack/react-query";
import { AppShell } from "@/components/layout/AppShell";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Button } from "@/components/ui/button";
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
  AnomalyPanel,
  DecisionFusionPanel,
  GeometryResultPanel,
  YoloPanel,
} from "@/components/industrial/ResultPanels";
import { api } from "@/services/api";

export const Route = createFileRoute("/history/$id")({
  component: InspectionDetailPage,
});

function InspectionDetailPage() {
  const { id } = Route.useParams();
  const [layer, setLayer] = useState<"overlay" | "heatmap" | "mask" | "original">("overlay");
  const { data: inspection, isPending } = useQuery({
    queryKey: ["inspection", id],
    queryFn: () => api.getInspection(id),
  });

  if (isPending) {
    return (
      <AppShell title="Inspection Detail">
        <p className="text-sm text-muted-foreground">Loading inspection record...</p>
      </AppShell>
    );
  }

  if (!inspection) {
    return (
      <AppShell title="Inspection Detail">
        <Panel title="Record not found">
          <p className="text-sm text-muted-foreground">
            No inspection record exists for <span className="mono">{id}</span>.
          </p>
          <Button asChild variant="outline" className="mt-3">
            <Link to="/history">Back to history</Link>
          </Button>
        </Panel>
      </AppShell>
    );
  }

  const src =
    (layer === "heatmap" && inspection.heatmap_url) ||
    (layer === "mask" && inspection.mask_url) ||
    (layer === "overlay" && inspection.overlay_url) ||
    inspection.image_url;

  return (
    <AppShell
      title={inspection.id}
      subtitle={`${inspection.category} · batch ${inspection.batch_id}`}
      actions={
        <>
          <StatusBadge status={inspection.verdict} />
          <Button asChild variant="outline" size="sm">
            <Link to="/history">Back to history</Link>
          </Button>
        </>
      }
    >
      <div className="grid gap-3 xl:grid-cols-[minmax(0,2fr)_minmax(340px,1fr)]">
        <div className="space-y-3">
          <Panel title="Captured Image & Layers" bodyClassName="p-3">
            <Tabs value={layer} onValueChange={(v) => setLayer(v as typeof layer)}>
              <TabsList className="mb-2">
                <TabsTrigger value="overlay">Combined Overlay</TabsTrigger>
                <TabsTrigger value="heatmap" disabled={!inspection.heatmap_url}>
                  Heatmap
                </TabsTrigger>
                <TabsTrigger value="mask" disabled={!inspection.mask_url}>
                  Defect Mask
                </TabsTrigger>
                <TabsTrigger value="original">Original</TabsTrigger>
              </TabsList>
            </Tabs>
            <ImageViewer
              src={src}
              alt={`Inspection ${inspection.id}`}
              className="aspect-[16/10] w-full"
              priority
            >
              {layer === "overlay" && (
                <InspectionOverlays inspection={inspection} overlays={defaultOverlays} />
              )}
            </ImageViewer>
          </Panel>

          <DecisionFusionPanel inspection={inspection} />

          {inspection.reviews && inspection.reviews.length > 0 && (
            <Panel title="Reviewer Audit Trail">
              <ul className="space-y-2 text-xs">
                {inspection.reviews.map((rv) => (
                  <li key={rv.id} className="rounded-sm border border-border bg-panel p-2.5">
                    <div className="flex items-center justify-between">
                      <span className="font-semibold">
                        {rv.reviewer}: {rv.original_verdict} → {rv.reviewer_decision}
                      </span>
                      <span className="mono text-muted-foreground">
                        {rv.created_at.slice(0, 19).replace("T", " ")}
                      </span>
                    </div>
                    {rv.reason && <p className="mt-1 text-muted-foreground">{rv.reason}</p>}
                  </li>
                ))}
              </ul>
            </Panel>
          )}
        </div>

        <div className="space-y-3">
          <Panel title="Summary">
            <OutcomeBanner outcome={inspection.verdict} headline={inspection.explanation} />
            <div className="mt-3">
              <FieldRow label="Inspection ID" value={inspection.id} mono />
              <FieldRow label="Category" value={inspection.category} mono />
              <FieldRow label="Original AI" value={<StatusBadge status={inspection.ai_verdict} />} />
              <FieldRow label="Review Status" value={inspection.review_status} mono />
              <FieldRow label="Operator" value={inspection.operator} />
              <FieldRow label="Latency" value={`${inspection.latency_ms.toFixed(1)} ms`} mono />
            </div>
          </Panel>
          <GeometryResultPanel inspection={inspection} />
          <AnomalyPanel inspection={inspection} />
          <YoloPanel inspection={inspection} />
        </div>
      </div>
    </AppShell>
  );
}
