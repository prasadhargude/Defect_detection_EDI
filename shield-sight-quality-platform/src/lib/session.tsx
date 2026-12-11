import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";
import type { ReactNode } from "react";
import type { UserRole } from "@/types/inspection";

export interface SessionUser {
  name: string;
  role: UserRole;
}

interface SessionValue {
  user: SessionUser | null;
  ready: boolean;
  login: (user: SessionUser) => void;
  logout: () => void;
}

const STORAGE_KEY = "fitwel.session";

const SessionContext = createContext<SessionValue | null>(null);

export const ROLE_LABEL: Record<UserRole, string> = {
  OPERATOR: "Operator",
  QUALITY_ENGINEER: "Quality Engineer",
  ADMIN: "Administrator",
};

/** Client-side navigation gating only — real permissions belong on the backend. */
export const ROLE_ROUTES: Record<UserRole, string[]> = {
  OPERATOR: ["/dashboard", "/live", "/history", "/review", "/system-health"],
  QUALITY_ENGINEER: [
    "/dashboard",
    "/live",
    "/history",
    "/analytics",
    "/parts",
    "/models",
    "/dataset",
    "/review",
    "/reports",
    "/system-health",
  ],
  ADMIN: ["*"],
};

export function SessionProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<SessionUser | null>(null);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    try {
      const raw = window.localStorage.getItem(STORAGE_KEY);
      if (raw) setUser(JSON.parse(raw) as SessionUser);
    } catch {
      /* ignore corrupt session */
    }
    setReady(true);
  }, []);

  const login = useCallback((next: SessionUser) => {
    setUser(next);
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
  }, []);

  const logout = useCallback(() => {
    setUser(null);
    window.localStorage.removeItem(STORAGE_KEY);
  }, []);

  const value = useMemo(() => ({ user, ready, login, logout }), [user, ready, login, logout]);
  return <SessionContext.Provider value={value}>{children}</SessionContext.Provider>;
}

export function useSession() {
  const ctx = useContext(SessionContext);
  if (!ctx) throw new Error("useSession must be used inside SessionProvider");
  return ctx;
}

export function canAccess(role: UserRole | undefined, path: string) {
  if (!role) return false;
  const allowed = ROLE_ROUTES[role];
  return allowed.includes("*") || allowed.includes(path);
}
