import { createFileRoute } from "@tanstack/react-router";
import { useQuery } from "@tanstack/react-query";
import { AppShell } from "@/components/layout/AppShell";
import { cn } from "@/lib/utils";
import { Panel, StatusBadge, StatusDot } from "@/components/industrial/primitives";
import { api } from "@/services/api";

export const Route = createFileRoute("/system-health")({
  component: SystemHealthPage,
});

function resourceTone(v: number) {
  return v >= 85 ? "fail" : v >= 70 ? "review" : "pass";
}

function SystemHealthPage() {
  const { data } = useQuery({ queryKey: ["system-health"], queryFn: api.getSystemHealth });

  if (!data) {
    return (
      <AppShell title="System Health">
        <p className="text-sm text-muted-foreground">Reading station telemetry...</p>
      </AppShell>
    );
  }

  return (
    <AppShell
      title="System Health"
      subtitle="Live FastAPI backend, model registry, database, and host resource telemetry"
      actions={<StatusDot status={data.status} label={`System ${data.status}`} />}
    >
      <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-4">
        {data.subsystems.map((s) => (
          <Panel key={s.name} title={s.name} actions={<StatusBadge status={s.status} />}>
            <p className="mono text-xs text-muted-foreground">{s.detail}</p>
          </Panel>
        ))}
      </div>

      <Panel title="Host Resource Utilisation" className="mt-3">
        <ul className="space-y-3">
          {data.resources.map((r) => {
            const tone = resourceTone(r.value);
            return (
              <li key={r.name}>
                <div className="flex items-center justify-between">
                  <span className="label-tech">{r.name}</span>
                  <span className="mono text-sm">
                    {r.value}
                    {r.unit}
                  </span>
                </div>
                <div className="mt-1 h-2 overflow-hidden rounded-sm bg-secondary">
                  <div
                    className={cn(
                      "h-full",
                      tone === "pass" && "bg-pass",
                      tone === "review" && "bg-review",
                      tone === "fail" && "bg-fail",
                    )}
                    style={{ width: `${Math.min(100, r.value)}%` }}
                  />
                </div>
              </li>
            );
          })}
        </ul>
      </Panel>
    </AppShell>
  );
}
