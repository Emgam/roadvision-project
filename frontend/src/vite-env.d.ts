/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** Where the browser reaches roadvision-serve; "/api" (same origin, proxied) by default. */
  readonly VITE_API_BASE?: string;
}
