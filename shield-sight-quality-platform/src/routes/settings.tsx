import { createFileRoute } from "@tanstack/react-router";
import { useQuery } from "@tanstack/react-query";
import { AppShell } from "@/components/layout/AppShell";
import { FieldRow, Panel } from "@/components/industrial/primitives";
import { ROLE_LABEL, useSession } from "@/lib/session";
import { api } from "@/services/api";

export const Route = createFileRoute("/settings")({
  component: SettingsPage,
});

function SettingsPage() {
  const { user } = useSession();
  const { data: categories } = useQuery({
    queryKey: ["categories"],
    queryFn: api.getCategories,
  });

  return (
    <AppShell
      title="Station Settings"
      subtitle="Configuration is driven by YAML files under configs/ (defaults.yaml, models.yaml, categories/, fusion/)"
    >
      <div className="grid gap-3 xl:grid-cols-2">
        <Panel title="Active Session">
          <FieldRow label="User" value={user?.name ?? "—"} mono />
          <FieldRow label="Role" value={user ? ROLE_LABEL[user.role] : "—"} />
          <FieldRow label="API Base" value="/api (FastAPI)" mono />
          <FieldRow label="Loaded Categories" value={categories?.length ?? 7} mono />
        </Panel>

        <Panel title="Configuration Files">
          <p className="text-xs text-muted-foreground">
            Per Section 1.4 of the engineering spec, thresholds, input resolutions, model
            selection, and fusion rules are stored in versioned YAML files under{" "}
            <code>configs/</code> rather than browser state:
          </p>
          <ul className="mono mt-3 space-y-1 text-xs text-muted-foreground">
            <li>configs/defaults.yaml</li>
            <li>configs/models.yaml</li>
            <li>configs/categories/&lt;category&gt;.yaml</li>
            <li>configs/fusion/&lt;category&gt;.yaml</li>
            <li>models/geometry/&lt;casting_category&gt;/tolerances.json</li>
          </ul>
        </Panel>
      </div>
    </AppShell>
  );
}
