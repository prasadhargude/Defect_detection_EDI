import { createFileRoute } from "@tanstack/react-router";
import { useQuery } from "@tanstack/react-query";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { AppShell } from "@/components/layout/AppShell";
import { KpiCard, Panel } from "@/components/industrial/primitives";
import { api } from "@/services/api";

export const Route = createFileRoute("/analytics")({
  component: AnalyticsPage,
});

function AnalyticsPage() {
  const { data: dash } = useQuery({ queryKey: ["dashboard"], queryFn: api.getDashboard });
  const { data: inspections } = useQuery({
    queryKey: ["inspections"],
    queryFn: () => api.getInspections(),
  });

  const rows = inspections ?? [];
  const total = rows.length || 1;
  const anomRate = (((dash?.anomalous ?? 0) / total) * 100).toFixed(1);
  const revRate = (((dash?.review_required ?? 0) / total) * 100).toFixed(1);

  const reasonCounts: Record<string, number> = {};
  for (const it of rows) {
    for (const code of it.reason_codes) {
      reasonCounts[code] = (reasonCounts[code] ?? 0) + 1;
    }
  }
  const reasonData = Object.entries(reasonCounts).map(([code, count]) => ({ code, count }));

  return (
    <AppShell
      title="Inspection Analytics"
      subtitle="Live FAR / FRR / review-rate telemetry and reason code distribution"
    >
      <div className="grid grid-cols-2 gap-3 xl:grid-cols-4">
        <KpiCard label="Total Inspected" value={dash?.total_inspected ?? 0} tone="info" />
        <KpiCard label="Normal Rate" value={dash ? dash.pass_rate.toFixed(1) : "0.0"} unit="%" tone="pass" />
        <KpiCard label="Anomalous Rate" value={anomRate} unit="%" tone="fail" />
        <KpiCard label="Review Rate" value={revRate} unit="%" tone="review" />
      </div>

      <div className="mt-3 grid gap-3 xl:grid-cols-2">
        <Panel title="Category Breakdown">
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={dash?.category_breakdown ?? []}>
                <CartesianGrid vertical={false} stroke="var(--color-border)" />
                <XAxis dataKey="category" stroke="var(--color-muted-foreground)" fontSize={11} />
                <YAxis stroke="var(--color-muted-foreground)" fontSize={11} />
                <Tooltip
                  contentStyle={{
                    background: "var(--color-popover)",
                    border: "1px solid var(--color-border)",
                    borderRadius: 4,
                    fontSize: 12,
                  }}
                />
                <Bar dataKey="total" name="Total" fill="var(--color-chart-1)" radius={[2, 2, 0, 0]} />
                <Bar
                  dataKey="anomalous"
                  name="Anomalous"
                  fill="var(--color-chart-4)"
                  radius={[2, 2, 0, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Panel>

        <Panel title="Reason Code Frequency">
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={reasonData} layout="vertical" margin={{ left: 32 }}>
                <CartesianGrid horizontal={false} stroke="var(--color-border)" />
                <XAxis type="number" stroke="var(--color-muted-foreground)" fontSize={11} />
                <YAxis
                  dataKey="code"
                  type="category"
                  width={140}
                  stroke="var(--color-muted-foreground)"
                  fontSize={10}
                />
                <Tooltip
                  contentStyle={{
                    background: "var(--color-popover)",
                    border: "1px solid var(--color-border)",
                    borderRadius: 4,
                    fontSize: 12,
                  }}
                />
                <Bar dataKey="count" fill="var(--color-chart-3)" radius={[0, 2, 2, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Panel>
      </div>
    </AppShell>
  );
}
