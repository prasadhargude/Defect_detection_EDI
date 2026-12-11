import { useEffect, useState } from "react";
import type { ReactNode } from "react";
import { Link, useNavigate, useRouterState } from "@tanstack/react-router";
import { useQuery } from "@tanstack/react-query";
import {
  Activity,
  BarChart3,
  Bell,
  BrainCircuit,
  Boxes,
  Database,
  FileText,
  History,
  LayoutDashboard,
  ListChecks,
  LogOut,
  Menu,
  ScanLine,
  Settings,
} from "lucide-react";
import { cn } from "@/lib/utils";
import { Button } from "@/components/ui/button";
import { Sheet, SheetContent, SheetHeader, SheetTitle, SheetTrigger } from "@/components/ui/sheet";
import { StatusDot } from "@/components/industrial/primitives";
import { ROLE_LABEL, canAccess, useSession } from "@/lib/session";
import { api } from "@/services/api";

const NAV = [
  { to: "/dashboard", label: "Dashboard", icon: LayoutDashboard },
  { to: "/live", label: "Live Inspection", icon: ScanLine },
  { to: "/history", label: "Inspection History", icon: History },
  { to: "/review", label: "Review Queue", icon: ListChecks },
  { to: "/models", label: "AI Models (models/)", icon: BrainCircuit },
  { to: "/dataset", label: "HSS-IAD Dataset", icon: Database },
  { to: "/parts", label: "Categories & Config", icon: Boxes },
  { to: "/reports", label: "Reports & Export", icon: FileText },
  { to: "/analytics", label: "Analytics", icon: BarChart3 },
  { to: "/system-health", label: "System Health", icon: Activity },
  { to: "/settings", label: "Settings", icon: Settings },
] as const;

function Clock() {
  const [now, setNow] = useState<string>("--:--:--");
  useEffect(() => {
    const tick = () => setNow(new Date().toLocaleTimeString([], { hour12: false }));
    tick();
    const id = setInterval(tick, 1000);
    return () => clearInterval(id);
  }, []);
  return <span className="mono text-xs text-muted-foreground">{now}</span>;
}

function NavList({ onNavigate }: { onNavigate?: () => void }) {
  const { user } = useSession();
  const pathname = useRouterState({ select: (s) => s.location.pathname });
  return (
    <nav className="flex flex-col gap-0.5 p-2">
      {NAV.map(({ to, label, icon: Icon }) => {
        const allowed = canAccess(user?.role, to);
        const active = pathname === to || pathname.startsWith(`${to}/`);
        return (
          <Link
            key={to}
            to={to}
            onClick={onNavigate}
            aria-disabled={!allowed}
            title={allowed ? label : `${label} — restricted for your role`}
            className={cn(
              "flex items-center gap-2.5 rounded-sm px-2.5 py-2 text-[13px] font-medium transition-colors",
              active
                ? "bg-sidebar-accent text-sidebar-accent-foreground shadow-[inset_2px_0_0_0_var(--color-info)]"
                : "text-sidebar-foreground hover:bg-sidebar-accent/60",
              !allowed && "pointer-events-none opacity-35",
            )}
          >
            <Icon className="size-4 shrink-0" aria-hidden />
            <span className="truncate">{label}</span>
          </Link>
        );
      })}
    </nav>
  );
}

function NotificationDrawer() {
  const { data: queue } = useQuery({
    queryKey: ["review-queue"],
    queryFn: api.getReviewQueue,
    staleTime: 15_000,
  });
  const pendingCount = (queue ?? []).filter((q) => q.verdict === "REVIEW").length;

  return (
    <Sheet>
      <SheetTrigger asChild>
        <Button variant="ghost" size="icon" className="relative size-8" aria-label="Notifications">
          <Bell className="size-4" />
          {pendingCount > 0 && (
            <span className="absolute top-1 right-1 size-1.5 rounded-full bg-review" aria-hidden />
          )}
        </Button>
      </SheetTrigger>
      <SheetContent className="w-full bg-card sm:max-w-md">
        <SheetHeader>
          <SheetTitle className="text-sm tracking-wide uppercase">Station Alerts</SheetTitle>
        </SheetHeader>
        <div className="space-y-2 overflow-y-auto px-4 pb-4">
          {pendingCount === 0 ? (
            <p className="text-xs text-muted-foreground">No pending review alerts.</p>
          ) : (
            (queue ?? []).slice(0, 10).map((item) => (
              <div key={item.id} className="rounded-sm border border-border bg-panel p-3">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[11px] font-bold tracking-wide text-review uppercase">
                    {item.verdict} · {item.category}
                  </span>
                  <span className="mono text-[10px] text-muted-foreground">{item.id}</span>
                </div>
                <p className="mt-1 text-xs text-muted-foreground">{item.explanation}</p>
              </div>
            ))
          )}
        </div>
      </SheetContent>
    </Sheet>
  );
}

export function AppShell({
  title,
  subtitle,
  actions,
  children,
}: {
  title: string;
  subtitle?: string;
  actions?: ReactNode;
  children: ReactNode;
}) {
  const { user, ready, logout } = useSession();
  const navigate = useNavigate();
  const { data: modelsData, isError: apiOffline } = useQuery({
    queryKey: ["models"],
    queryFn: api.getModels,
    staleTime: 30_000,
  });

  useEffect(() => {
    if (ready && !user) void navigate({ to: "/" });
  }, [ready, user, navigate]);

  if (!user) {
    return (
      <div className="flex min-h-screen items-center justify-center text-sm text-muted-foreground">
        Loading inspection console…
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-background">
      <header className="fixed inset-x-0 top-0 z-30 flex h-12 items-center gap-3 border-b border-border bg-sidebar px-3">
        <Sheet>
          <SheetTrigger asChild>
            <Button variant="ghost" size="icon" className="size-8 lg:hidden" aria-label="Open navigation">
              <Menu className="size-4" />
            </Button>
          </SheetTrigger>
          <SheetContent side="left" className="w-64 bg-sidebar p-0">
            <SheetHeader className="border-b border-sidebar-border">
              <SheetTitle className="text-sm tracking-wide uppercase">Navigation</SheetTitle>
            </SheetHeader>
            <NavList />
          </SheetContent>
        </Sheet>

        <Link to="/dashboard" className="flex items-center gap-2.5">
          <span className="flex size-7 items-center justify-center rounded-sm border border-info/50 bg-info-muted text-[11px] font-bold text-info">
            HS
          </span>
          <span className="hidden leading-tight sm:block">
            <span className="block text-[10px] tracking-[0.18em] text-muted-foreground uppercase">
              HSS-IAD Benchmark & QA
            </span>
            <span className="block text-[12px] font-bold tracking-wide">
              HYBRID METALLIC INSPECTION
            </span>
          </span>
        </Link>

        <div className="ml-auto hidden items-center gap-4 xl:flex">
          <StatusDot
            status={apiOffline ? "DOWN" : "OK"}
            label={apiOffline ? "API offline" : "API online"}
          />
          <StatusDot
            status={(modelsData?.loaded_count ?? 0) > 0 ? "OK" : "WARN"}
            label={`${modelsData?.loaded_count ?? 0} ML weights loaded`}
          />
          <StatusDot status="OK" label="Geometry ready" />
          <Clock />
        </div>
        <div className="ml-auto xl:ml-0">
          <NotificationDrawer />
        </div>
      </header>

      <aside className="fixed top-12 bottom-0 left-0 z-20 hidden w-56 flex-col border-r border-sidebar-border bg-sidebar lg:flex">
        <div className="flex-1 overflow-y-auto">
          <NavList />
        </div>
        <div className="border-t border-sidebar-border p-3">
          <div className="text-[13px] font-semibold">{user.name}</div>
          <div className="label-tech">{ROLE_LABEL[user.role]}</div>
          <Button
            variant="outline"
            size="sm"
            className="mt-2 w-full justify-start gap-2"
            onClick={() => {
              logout();
              void navigate({ to: "/" });
            }}
          >
            <LogOut className="size-3.5" /> Logout
          </Button>
        </div>
      </aside>

      <main className="pt-12 lg:pl-56">
        <div className="flex flex-wrap items-end justify-between gap-3 border-b border-border bg-panel px-4 py-3">
          <div>
            <h1 className="text-lg font-bold tracking-tight uppercase">{title}</h1>
            {subtitle && <p className="text-xs text-muted-foreground">{subtitle}</p>}
          </div>
          {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
        </div>
        <div className="p-4">{children}</div>
        <footer className="border-t border-border px-4 py-3 text-[11px] text-muted-foreground">
          HSS-IAD Inspection System — assists human inspectors with explainable verdicts and a
          review queue (Track A unsupervised + Track B hybrid).
        </footer>
      </main>
    </div>
  );
}
