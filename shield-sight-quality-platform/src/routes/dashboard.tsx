import { createFileRoute, Link, useNavigate } from "@tanstack/react-router";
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
import { Button } from "@/components/ui/button";
import {
  DemoDataNotice,
  KpiCard,
  Panel,
  StatusBadge,
} from "@/components/industrial/primitives";
import { api } from "@/services/api";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";

export const Route = createFileRoute("/dashboard")({
  component: DashboardPage,
});

function DashboardPage() {
  const navigate = useNavigate();
  const { data } = useQuery({ queryKey: ["dashboard"], queryFn: api.getDashboard });
  const { data: models } = useQuery({ queryKey: ["models"], queryFn: api.getModels });

  return (
    <AppShell
      title="Inspection Overview"
      subtitle="Live telemetry from SQLAlchemy inspection records and drop-in models/"
      actions={
        <div className="flex items-center gap-2">
          <DemoDataNotice />
          <Button asChild size="sm">
            <Link to="/live">New Inspection</Link>
          </Button>
        </div>
      }
    >
      <div className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-6">
        <KpiCard label="Total inspected" value={data?.total_inspected ?? 0} tone="info" />
        <KpiCard label="Normal" value={data?.normal ?? 0} tone="pass" />
        <KpiCard label="Anomalous" value={data?.anomalous ?? 0} tone="fail" />
        <KpiCard label="Review required" value={data?.review_required ?? 0} tone="review" />
        <KpiCard label="Pass rate" value={data ? data.pass_rate.toFixed(1) : "0.0"} unit="%" tone="pass" />
        <KpiCard
          label="Avg latency"
          value={data ? data.avg_latency_ms.toFixed(1) : "0.0"}
          unit="ms"
          tone="info"
        />
      </div>

      <div className="mt-3 grid gap-3 xl:grid-cols-2">
        <Panel
          title="Inspections by Category"
          subtitle="Total inspected vs anomalous count"
        >
          <div className="h-64">
            {(data?.category_breakdown?.length ?? 0) === 0 ? (
              <div className="flex h-full items-center justify-center text-xs text-muted-foreground">
                No inspections recorded yet. Run an inspection on the Live Inspection page.
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={data?.category_breakdown ?? []}>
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
            )}
          </div>
        </Panel>

        <Panel
          title="Loaded Model Slots"
          subtitle={`Directory: ${models?.models_dir ?? "models/"}`}
          actions={
            <Button asChild size="sm" variant="outline">
              <Link to="/models">Manage models/</Link>
            </Button>
          }
        >
          <div className="space-y-2 text-xs">
            <p className="text-muted-foreground">
              Loaded ML weights: <strong className="text-foreground">{models?.loaded_count ?? 0}</strong>{" "}
              of {models?.total_slots ?? 0} configured slots. OpenCV/SciPy geometry is active for all
              3 casting classes.
            </p>
            <div className="grid grid-cols-2 gap-2 pt-2">
              {(models?.items ?? [])
                .filter((m) => m.loaded)
                .slice(0, 6)
                .map((m) => (
                  <div
                    key={`${m.model_type}-${m.category}`}
                    className="rounded-sm border border-pass/40 bg-pass-muted p-2"
                  >
                    <div className="font-semibold">
                      {m.model_type} · {m.category}
                    </div>
                    <div className="mono text-[10px] text-muted-foreground">
                      {m.backend} · thr {m.threshold}
                    </div>
                  </div>
                ))}
            </div>
          </div>
        </Panel>
      </div>

      <Panel title="Recent Inspections" className="mt-3" bodyClassName="p-0">
        <div className="overflow-x-auto">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>ID</TableHead>
                <TableHead>Category</TableHead>
                <TableHead>Time</TableHead>
                <TableHead>Verdict</TableHead>
                <TableHead>Reason Codes</TableHead>
                <TableHead className="text-right">Score</TableHead>
                <TableHead className="text-right">Latency</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {(data?.recent ?? []).map((i) => (
                <TableRow
                  key={i.id}
                  className="cursor-pointer"
                  onClick={() => void navigate({ to: "/history/$id", params: { id: i.id } })}
                >
                  <TableCell className="mono text-xs">{i.id}</TableCell>
                  <TableCell className="mono text-xs">{i.category}</TableCell>
                  <TableCell className="mono text-xs text-muted-foreground">
                    {i.timestamp.slice(0, 19).replace("T", " ")}
                  </TableCell>
                  <TableCell>
                    <StatusBadge status={i.verdict} />
                  </TableCell>
                  <TableCell className="mono text-xs">
                    {i.reason_codes.join(", ") || "—"}
                  </TableCell>
                  <TableCell className="mono text-right text-xs">{i.score.toFixed(3)}</TableCell>
                  <TableCell className="mono text-right text-xs">
                    {i.latency_ms.toFixed(1)} ms
                  </TableCell>
                </TableRow>
              ))}
              {(data?.recent?.length ?? 0) === 0 && (
                <TableRow>
                  <TableCell colSpan={7} className="py-8 text-center text-sm text-muted-foreground">
                    No inspections yet. Upload an image in Live Inspection to get started.
                  </TableCell>
                </TableRow>
              )}
            </TableBody>
          </Table>
        </div>
      </Panel>
    </AppShell>
  );
}
