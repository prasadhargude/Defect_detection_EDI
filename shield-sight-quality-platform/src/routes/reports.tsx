import { useState } from "react";
import { createFileRoute } from "@tanstack/react-router";
import { useQuery } from "@tanstack/react-query";
import { Download, FileText } from "lucide-react";
import { AppShell } from "@/components/layout/AppShell";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { Panel, StatusBadge } from "@/components/industrial/primitives";
import { API_BASE, api } from "@/services/api";

export const Route = createFileRoute("/reports")({
  component: ReportsPage,
});

const ALL = "ALL";

function ReportsPage() {
  const [category, setCategory] = useState(ALL);
  const [result, setResult] = useState(ALL);
  const { data: categories } = useQuery({
    queryKey: ["categories"],
    queryFn: api.getCategories,
  });
  const { data } = useQuery({
    queryKey: ["reports", category, result],
    queryFn: () => api.getReports(category, result),
  });

  const buildQs = () => {
    const p = new URLSearchParams();
    if (category !== ALL) p.set("category", category);
    if (result !== ALL) p.set("result", result);
    const s = p.toString();
    return s ? `?${s}` : "";
  };

  return (
    <AppShell
      title="Reports & Export"
      subtitle="Export traceable inspection logs in CSV or PDF format"
    >
      <Panel title="Report Filters" bodyClassName="p-3">
        <div className="grid gap-3 md:grid-cols-4">
          <div>
            <Label className="label-tech">Category</Label>
            <Select value={category} onValueChange={setCategory}>
              <SelectTrigger className="mt-1 h-8 w-full">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value={ALL}>All Categories</SelectItem>
                {(categories ?? []).map((c) => (
                  <SelectItem key={c.id} value={c.id}>
                    {c.id}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
          <div>
            <Label className="label-tech">Verdict</Label>
            <Select value={result} onValueChange={setResult}>
              <SelectTrigger className="mt-1 h-8 w-full">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value={ALL}>All Verdicts</SelectItem>
                <SelectItem value="NORMAL">NORMAL</SelectItem>
                <SelectItem value="ANOMALOUS">ANOMALOUS</SelectItem>
                <SelectItem value="REVIEW">REVIEW</SelectItem>
              </SelectContent>
            </Select>
          </div>
          <div className="flex items-end gap-2 md:col-span-2">
            <Button asChild variant="outline" className="gap-1.5">
              <a href={`${API_BASE}/reports/export/csv${buildQs()}`} download>
                <Download className="size-3.5" /> Export CSV
              </a>
            </Button>
            <Button asChild className="gap-1.5">
              <a href={`${API_BASE}/reports/export/pdf${buildQs()}`} download>
                <FileText className="size-3.5" /> Export PDF
              </a>
            </Button>
            <span className="mono ml-auto text-xs text-muted-foreground">
              {data?.count ?? 0} matching records
            </span>
          </div>
        </div>
      </Panel>

      <Panel title="Preview Records" className="mt-3" bodyClassName="p-0">
        <div className="overflow-x-auto">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>ID</TableHead>
                <TableHead>Category</TableHead>
                <TableHead>Effective Verdict</TableHead>
                <TableHead>AI Original</TableHead>
                <TableHead>Reason Codes</TableHead>
                <TableHead className="text-right">Score</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {(data?.items ?? []).map((it) => (
                <TableRow key={it.id}>
                  <TableCell className="mono text-xs">{it.id}</TableCell>
                  <TableCell className="mono text-xs">{it.category}</TableCell>
                  <TableCell>
                    <StatusBadge status={it.verdict} />
                  </TableCell>
                  <TableCell>
                    <StatusBadge status={it.ai_verdict} icon={false} />
                  </TableCell>
                  <TableCell className="mono text-xs">{it.reason_codes.join(", ") || "—"}</TableCell>
                  <TableCell className="mono text-right text-xs">{it.score.toFixed(3)}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
      </Panel>
    </AppShell>
  );
}
