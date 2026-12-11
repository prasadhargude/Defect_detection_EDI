import { createFileRoute } from "@tanstack/react-router";
import { useQuery } from "@tanstack/react-query";
import { AppShell } from "@/components/layout/AppShell";
import { FieldRow, KpiCard, Panel } from "@/components/industrial/primitives";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { api } from "@/services/api";

export const Route = createFileRoute("/dataset")({
  component: DatasetPage,
});

function DatasetPage() {
  const { data } = useQuery({ queryKey: ["dataset"], queryFn: api.getDataset });

  if (!data || !data.available || !data.summary) {
    return (
      <AppShell title="HSS-IAD Dataset">
        <p className="text-sm text-muted-foreground">Loading Phase 1 dataset manifest...</p>
      </AppShell>
    );
  }

  const s = data.summary;
  return (
    <AppShell
      title="HSS-IAD Dataset Manifest"
      subtitle={`Leakage-safe stratified splits · seed=${s.seed} · val_frac=${s.val_frac}`}
    >
      <div className="grid grid-cols-2 gap-3 xl:grid-cols-4">
        <KpiCard label="Total images" value={s.total_images.toLocaleString()} tone="info" />
        <KpiCard
          label="Train (good only)"
          value={(s.splits["train"] ?? 0).toLocaleString()}
          hint="Unsupervised training split"
          tone="pass"
        />
        <KpiCard
          label="Validation (35%)"
          value={(s.splits["val"] ?? 0).toLocaleString()}
          hint="Threshold calibration & 5-fold YOLO CV"
          tone="review"
        />
        <KpiCard
          label="Test (65% locked)"
          value={(s.splits["test"] ?? 0).toLocaleString()}
          hint="Frozen for Phase 8 final validation"
          tone="fail"
        />
      </div>

      <Panel title="Manifest Provenance" className="mt-3">
        <FieldRow label="Manifest SHA-256" value={s.manifest_sha256} mono />
        <FieldRow label="Good images" value={(s.labels["good"] ?? 0).toLocaleString()} mono />
        <FieldRow label="Defective images" value={(s.labels["defective"] ?? 0).toLocaleString()} mono />
      </Panel>

      <Panel title="Per-Category Split Breakdown" className="mt-3" bodyClassName="p-0">
        <div className="overflow-x-auto">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Category</TableHead>
                <TableHead>Kind</TableHead>
                <TableHead className="text-right">Train Good</TableHead>
                <TableHead className="text-right">Val Good / Def</TableHead>
                <TableHead className="text-right">Test Good / Def</TableHead>
                <TableHead className="text-right">DISthresh FG</TableHead>
                <TableHead className="text-right">Total</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {(data.categories ?? []).map((c) => (
                <TableRow key={c.category}>
                  <TableCell className="mono text-xs font-semibold">{c.category}</TableCell>
                  <TableCell className="text-xs">{c.kind}</TableCell>
                  <TableCell className="mono text-right text-xs">{c.train_good}</TableCell>
                  <TableCell className="mono text-right text-xs">
                    {c.val_good} / {c.val_defective}
                  </TableCell>
                  <TableCell className="mono text-right text-xs">
                    {c.test_good} / {c.test_defective}
                  </TableCell>
                  <TableCell className="mono text-right text-xs">{c.fg_masks}</TableCell>
                  <TableCell className="mono text-right text-xs font-semibold">
                    {c.total_images}
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
      </Panel>

      <Panel title="Defect Area Statistics" className="mt-3" bodyClassName="p-0">
        <div className="overflow-x-auto">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Category</TableHead>
                <TableHead className="text-right">Defective N</TableHead>
                <TableHead className="text-right">Min Area</TableHead>
                <TableHead className="text-right">Median Area</TableHead>
                <TableHead className="text-right">Max Area</TableHead>
                <TableHead className="text-right">&lt; 0.1% Area</TableHead>
                <TableHead className="text-right">&lt; 0.5% Area</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {(data.defect_area_stats ?? []).map((a) => (
                <TableRow key={a.category}>
                  <TableCell className="mono text-xs font-semibold">{a.category}</TableCell>
                  <TableCell className="mono text-right text-xs">{a.defective_count}</TableCell>
                  <TableCell className="mono text-right text-xs">
                    {(a.min_area_frac * 100).toFixed(3)}%
                  </TableCell>
                  <TableCell className="mono text-right text-xs">
                    {(a.median_area_frac * 100).toFixed(3)}%
                  </TableCell>
                  <TableCell className="mono text-right text-xs">
                    {(a.max_area_frac * 100).toFixed(2)}%
                  </TableCell>
                  <TableCell className="mono text-right text-xs">{a.tiny_lt_0_1pct}</TableCell>
                  <TableCell className="mono text-right text-xs">{a.small_lt_0_5pct}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
      </Panel>
    </AppShell>
  );
}
