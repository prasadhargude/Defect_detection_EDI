import { useRef, useState } from "react";
import { createFileRoute } from "@tanstack/react-router";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { RefreshCw, Upload } from "lucide-react";
import { toast } from "sonner";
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
import { api } from "@/services/api";

export const Route = createFileRoute("/models")({
  component: ModelsPage,
});

const MODEL_TYPES = ["patchcore", "efficientad", "dinomaly", "uniad", "yolo_seg"] as const;
const CATEGORIES = [
  "Casting_class1",
  "Casting_class2",
  "Casting_class3",
  "KolektorSDD",
  "KolektorSDD2",
  "Magnetic-tile-defect",
  "STEEL",
  "unified",
] as const;

function ModelsPage() {
  const queryClient = useQueryClient();
  const { data } = useQuery({ queryKey: ["models"], queryFn: api.getModels });
  const [filterType, setFilterType] = useState("ALL");
  const [uploadType, setUploadType] = useState("patchcore");
  const [uploadCat, setUploadCat] = useState("Casting_class1");
  const fileRef = useRef<HTMLInputElement | null>(null);

  const rescan = async () => {
    try {
      const res = await api.reloadModels();
      void queryClient.invalidateQueries({ queryKey: ["models"] });
      toast.success(`Rescanned models/ (${res.loaded_count} loaded)`);
    } catch (err) {
      toast.error("Rescan failed", {
        description: err instanceof Error ? err.message : "Error",
      });
    }
  };

  const handleUpload = async (file: File) => {
    try {
      const fd = new FormData();
      fd.append("model_type", uploadType);
      fd.append("category", uploadCat);
      fd.append("file", file);
      const res = await api.uploadModelFile(fd);
      void queryClient.invalidateQueries({ queryKey: ["models"] });
      toast.success("Model uploaded and reloaded", { description: res.saved_to });
    } catch (err) {
      toast.error("Upload failed", {
        description: err instanceof Error ? err.message : "Error",
      });
    }
  };

  const rows = (data?.items ?? []).filter(
    (m) => filterType === "ALL" || m.model_type === filterType,
  );

  return (
    <AppShell
      title="AI Model Registry (models/)"
      subtitle="Drop trained Kaggle/Colab weights (.onnx, .pt, metadata.json) into models/ or upload below"
      actions={
        <Button size="sm" variant="outline" className="gap-1.5" onClick={() => void rescan()}>
          <RefreshCw className="size-3.5" /> Rescan models/
        </Button>
      }
    >
      <div className="grid gap-3 xl:grid-cols-2">
        <Panel
          title="Upload Model Artifact"
          subtitle={`Target folder: ${data?.models_dir ?? "models/"}`}
        >
          <div className="grid gap-3 sm:grid-cols-3">
            <div>
              <Label className="label-tech">Model Type</Label>
              <Select value={uploadType} onValueChange={setUploadType}>
                <SelectTrigger className="mt-1 h-8 w-full">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {MODEL_TYPES.map((t) => (
                    <SelectItem key={t} value={t}>
                      {t}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
            <div>
              <Label className="label-tech">Category</Label>
              <Select value={uploadCat} onValueChange={setUploadCat}>
                <SelectTrigger className="mt-1 h-8 w-full">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {CATEGORIES.map((c) => (
                    <SelectItem key={c} value={c}>
                      {c}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
            <div className="flex items-end">
              <input
                ref={fileRef}
                type="file"
                accept=".onnx,.pt,.ckpt,.pth,.json"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) void handleUpload(f);
                }}
              />
              <Button className="h-8 w-full gap-1.5" onClick={() => fileRef.current?.click()}>
                <Upload className="size-3.5" /> Upload .onnx / .pt / .json
              </Button>
            </div>
          </div>
          <p className="mt-3 text-xs text-muted-foreground">
            Or unzip <code>models_patchcore.zip</code> / <code>models_phase3.zip</code> /{" "}
            <code>models_yolo_seg.zip</code> from your Kaggle 2× T4 GPU notebooks directly into{" "}
            <code>models/</code> and click <strong>Rescan models/</strong>.
          </p>
        </Panel>

        <Panel title="Registry Summary">
          <div className="grid grid-cols-3 gap-3 text-center">
            <div className="rounded-sm border border-border bg-panel p-3">
              <div className="label-tech">Loaded</div>
              <div className="mono mt-1 text-2xl font-bold text-pass">
                {data?.loaded_count ?? 0}
              </div>
            </div>
            <div className="rounded-sm border border-border bg-panel p-3">
              <div className="label-tech">Total Slots</div>
              <div className="mono mt-1 text-2xl font-bold">{data?.total_slots ?? 0}</div>
            </div>
            <div className="rounded-sm border border-border bg-panel p-3">
              <div className="label-tech">Filter</div>
              <Select value={filterType} onValueChange={setFilterType}>
                <SelectTrigger className="mt-1 h-8 w-full">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="ALL">All Models</SelectItem>
                  {MODEL_TYPES.map((t) => (
                    <SelectItem key={t} value={t}>
                      {t}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
          </div>
        </Panel>
      </div>

      <Panel title="Registered Model Slots" className="mt-3" bodyClassName="p-0">
        <div className="overflow-x-auto">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Model</TableHead>
                <TableHead>Category</TableHead>
                <TableHead>Status</TableHead>
                <TableHead>Backend</TableHead>
                <TableHead className="text-right">Threshold</TableHead>
                <TableHead className="text-right">Val I-AUROC</TableHead>
                <TableHead className="text-right">Val AUPRO</TableHead>
                <TableHead>Artifact / Detail</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {rows.map((m) => (
                <TableRow key={`${m.model_type}-${m.category}`}>
                  <TableCell className="mono text-xs font-semibold">{m.model_type}</TableCell>
                  <TableCell className="mono text-xs">{m.category}</TableCell>
                  <TableCell>
                    <StatusBadge
                      status={m.loaded ? "PASS" : "WARN"}
                      label={m.loaded ? "Loaded" : "Awaiting weights"}
                    />
                  </TableCell>
                  <TableCell className="mono text-xs">{m.backend}</TableCell>
                  <TableCell className="mono text-right text-xs">{m.threshold.toFixed(3)}</TableCell>
                  <TableCell className="mono text-right text-xs">
                    {m.metrics_val?.["image_auroc"] !== undefined
                      ? m.metrics_val["image_auroc"].toFixed(4)
                      : "—"}
                  </TableCell>
                  <TableCell className="mono text-right text-xs">
                    {m.metrics_val?.["aupro_03"] !== undefined
                      ? m.metrics_val["aupro_03"].toFixed(4)
                      : "—"}
                  </TableCell>
                  <TableCell className="mono max-w-xs truncate text-xs text-muted-foreground">
                    {m.artifact_path ?? m.detail}
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
      </Panel>
    </AppShell>
  );
}
