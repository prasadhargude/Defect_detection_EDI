import { useState } from "react";
import { createFileRoute, Link } from "@tanstack/react-router";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import { AppShell } from "@/components/layout/AppShell";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { Label } from "@/components/ui/label";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { Panel, StatusBadge } from "@/components/industrial/primitives";
import { useSession } from "@/lib/session";
import { api } from "@/services/api";

export const Route = createFileRoute("/review")({
  component: ReviewQueuePage,
});

function ReviewQueuePage() {
  const queryClient = useQueryClient();
  const { user } = useSession();
  const { data } = useQuery({ queryKey: ["review-queue"], queryFn: api.getReviewQueue });
  const [reason, setReason] = useState("");

  const decide = async (id: string, decision: "NORMAL" | "ANOMALOUS" | "REINSPECT") => {
    try {
      await api.submitReview(id, decision, reason, user?.name ?? "Quality Engineer");
      void queryClient.invalidateQueries({ queryKey: ["review-queue"] });
      void queryClient.invalidateQueries({ queryKey: ["inspections"] });
      void queryClient.invalidateQueries({ queryKey: ["dashboard"] });
      toast.success(`Review recorded: ${decision}`, {
        description: "Original AI verdict is preserved in audit history.",
      });
    } catch (err) {
      toast.error("Failed to save review", {
        description: err instanceof Error ? err.message : "Error",
      });
    }
  };

  return (
    <AppShell
      title="Review Queue"
      subtitle="Human verification for REVIEW and overridden inspections (original AI verdict is never deleted)"
      actions={
        <span className="mono text-xs text-muted-foreground">
          {(data ?? []).filter((r) => r.verdict === "REVIEW").length} open
        </span>
      }
    >
      <Panel title="Pending & Overridden Items" bodyClassName="p-0">
        <div className="overflow-x-auto">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Image</TableHead>
                <TableHead>Inspection ID</TableHead>
                <TableHead>Category</TableHead>
                <TableHead>AI Verdict</TableHead>
                <TableHead>Effective</TableHead>
                <TableHead className="text-right">Score</TableHead>
                <TableHead>Reasons</TableHead>
                <TableHead className="text-right">Action</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {(data ?? []).map((r) => (
                <TableRow key={r.id}>
                  <TableCell>
                    {r.image_url && (
                      <img
                        src={r.overlay_url || r.image_url}
                        alt={r.id}
                        loading="lazy"
                        className="h-12 w-16 rounded-sm border border-border object-cover"
                      />
                    )}
                  </TableCell>
                  <TableCell className="mono text-xs">{r.id}</TableCell>
                  <TableCell className="mono text-xs">{r.category}</TableCell>
                  <TableCell>
                    <StatusBadge status={r.ai_verdict} />
                  </TableCell>
                  <TableCell>
                    <StatusBadge status={r.verdict} />
                  </TableCell>
                  <TableCell className="mono text-right text-xs">{r.score.toFixed(3)}</TableCell>
                  <TableCell className="mono text-xs">
                    {r.reason_codes.join(", ") || "—"}
                  </TableCell>
                  <TableCell className="text-right">
                    <div className="flex justify-end gap-1.5">
                      <Button
                        size="sm"
                        variant="outline"
                        onClick={() => void decide(r.id, "NORMAL")}
                      >
                        Normal
                      </Button>
                      <Button
                        size="sm"
                        variant="outline"
                        onClick={() => void decide(r.id, "ANOMALOUS")}
                      >
                        Anomalous
                      </Button>
                      <Button asChild size="sm" variant="ghost">
                        <Link to="/history/$id" params={{ id: r.id }}>
                          Open
                        </Link>
                      </Button>
                    </div>
                  </TableCell>
                </TableRow>
              ))}
              {(data?.length ?? 0) === 0 && (
                <TableRow>
                  <TableCell colSpan={8} className="py-8 text-center text-sm text-muted-foreground">
                    Review queue is empty.
                  </TableCell>
                </TableRow>
              )}
            </TableBody>
          </Table>
        </div>
      </Panel>

      <Panel title="Reviewer Notes" className="mt-3">
        <Label htmlFor="review-reason" className="label-tech">
          Note attached to your next review action
        </Label>
        <Textarea
          id="review-reason"
          className="mt-1"
          rows={3}
          value={reason}
          onChange={(e) => setReason(e.target.value)}
          placeholder="e.g. Faint surface reflection within tolerance, confirmed normal."
        />
      </Panel>
    </AppShell>
  );
}
