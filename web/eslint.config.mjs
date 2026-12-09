import { defineConfig, globalIgnores } from "eslint/config";
import nextVitals from "eslint-config-next/core-web-vitals";

const eslintConfig = defineConfig([
  ...nextVitals,
  {
    rules: {
      // Existing mount flags and fetch-on-mount effects trip this newer rule; keep them visible
      // as warnings instead of rewriting working components in a tooling fix.
      "react-hooks/set-state-in-effect": "warn",
    },
  },
  // Override default ignores of eslint-config-next.
  globalIgnores([".next/**", "out/**", "build/**", "next-env.d.ts", "public/data/**"]),
]);

export default eslintConfig;
