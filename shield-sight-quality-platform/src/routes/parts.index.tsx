import { createFileRoute } from "@tanstack/react-router";
import { useQuery } from "@tanstack/react-query";
import { AppShell } from "@/components/layout/AppShell";
import { FieldRow, Panel, StatusBadge } from "@/components/industrial/primitives";
import { api } from "@/services/api";

export const Route = createFileRoute("/parts/")({
  component: CategoriesPage,
});

function CategoriesPage() {
  const { data } = useQuery({ queryKey: ["categories"], queryFn: api.getCategories });

  return (
    <AppShell
      title="Categories & Config"
      subtitle="YAML-driven per-category resolution, model selection, and calibrated thresholds (configs/categories/)"
    >
      <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
        {(data ?? []).map((c) => (
          <Panel
            key={c.id}
            title={c.id}
            subtitle={`${c.display_name} · ${c.kind}`}
            actions={
              <StatusBadge
                status={c.geometry_enabled ? "ACTIVE" : "INFO"}
                label={c.geometry_enabled ? "Geometry ON" : "Texture only"}
              />
            }
          >
            <FieldRow label="Production Model" value={c.anomaly_model} mono />
            <FieldRow
              label="Native Resolution"
              value={`${c.native_resolution[0]} × ${c.native_resolution[1]}`}
              mono
            />
            <FieldRow
              label="Model Input Size"
              value={`${c.input_size[0]} × ${c.input_size[1]}`}
              mono
            />
            <FieldRow label="Anomaly Threshold" value={c.anomaly_threshold.toFixed(3)} mono />
            <FieldRow label="Review Margin" value={c.review_margin.toFixed(3)} mono />
            <FieldRow label="YOLO Conf Thr" value={c.yolo_conf_threshold.toFixed(2)} mono />
            <FieldRow label="Fusion Mode" value={c.fusion_mode} mono />
          </Panel>
        ))}
      </div>
    </AppShell>
  );
}
