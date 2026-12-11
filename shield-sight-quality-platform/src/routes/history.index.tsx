import { useState } from "react";
import { createFileRoute, useNavigate } from "@tanstack/react-router";
import { useQuery } from "@tanstack/react-query";
import { Search } from "lucide-react";
import { AppShell } from "@/components/layout/AppShell";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Button } from "@/components/ui/button";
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
import { api, type InspectionQuery } from "@/services/api";

export const Route = createFileRoute("/history/")({
  component: HistoryPage,
});

const ALL = "ALL";

function HistoryPage() {
  const navigate = useNavigate();
  const [filters, setFilters] = useState<InspectionQuery>({});
  const { data: categories } = useQuery({
    queryKey: ["categories"],
    queryFn: api.getCategories,
  });
  const { data } = useQuery({
    queryKey: ["inspections", filters],
    queryFn: () => api.getInspections(filters),
  });

  const set = (key: keyof InspectionQuery, value: string) =>
    setFilters((f) => ({ ...f, [key]: value }));

  return (
    <AppShell
      title="Inspection History"
      subtitle="Traceable inspection records stored in SQL database"
    >
      <Panel title="Filters" bodyClassName="p-3">
        <div className="grid gap-3 md:grid-cols-4">
          <div className="md:col-span-2">
            <Label className="label-tech">Search</Label>
            <div className="relative mt-1">
              <Search className="absolute top-2.5 left-2 size-3.5 text-muted-foreground" />
              <Input
                className="h-8 pl-7"
                placeholder="Search ID, category, batch, or reason"
                value={filters.search ?? ""}
                onChange={(e) => set("search", e.target.value)}
              />
            </div>
          </div>
          <div>
            <Label className="label-tech">Category</Label>
            <Select
              value={filters.category ?? ALL}
              onValueChange={(v) => set("category", v)}
            >
              <SelectTrigger className="mt-1 h-8 w-full">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value={ALL}>All</SelectItem>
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
            <Select
              value={filters.result ?? ALL}
              onValueChange={(v) => set("result", v)}
            >
              <SelectTrigger className="mt-1 h-8 w-full">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value={ALL}>All</SelectItem>
                <SelectItem value="NORMAL">NORMAL</SelectItem>
                <SelectItem value="ANOMALOUS">ANOMALOUS</SelectItem>
                <SelectItem value="REVIEW">REVIEW</SelectItem>
              </SelectContent>
            </Select>
          </div>
        </div>
        <div className="mt-2 flex items-center justify-between">
          <Button variant="ghost" size="sm" onClick={() => setFilters({})}>
            Clear filters
          </Button>
          <span className="mono text-xs text-muted-foreground">
            {data?.length ?? 0} records
          </span>
        </div>
      </Panel>

      <Panel title="Inspection Records" className="mt-3" bodyClassName="p-0">
        <div className="overflow-x-auto">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>ID</TableHead>
                <TableHead>Category</TableHead>
                <TableHead>Timestamp</TableHead>
                <TableHead>Verdict</TableHead>
                <TableHead>AI Original</TableHead>
                <TableHead>Reason Codes</TableHead>
                <TableHead className="text-right">Score</TableHead>
                <TableHead className="text-right">Latency</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {(data ?? []).map((i) => (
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
                  <TableCell>
                    <StatusBadge status={i.ai_verdict} icon={false} />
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
              {data?.length === 0 && (
                <TableRow>
                  <TableCell colSpan={8} className="py-8 text-center text-sm text-muted-foreground">
                    No inspection records match your filters.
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
