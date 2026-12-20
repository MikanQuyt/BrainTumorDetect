import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./src/**/*.{js,ts,jsx,tsx,mdx}"],
  theme: {
    extend: {
      colors: {
        brand: {
          green: "#A8DF8E",
          "green-hover": "#96D679",
          "green-soft": "#E9FBD9",
          "green-deep": "#315823",
          cream: "#F0FFDF",
          "cream-tint": "#F8FFF2",
          pink: "#FFD8DF",
          "pink-hover": "#FFC5D0",
          "pink-soft": "#FFF4F6",
          rose: "#FFAAB8",
          "rose-deep": "#942B43",
        },
        ink: {
          main: "#30352F",
          body: "#525C4F",
          muted: "#788274",
        },
        line: {
          soft: "#D8E6D0",
          strong: "#BDD4B2",
          pink: "#F3BCC7",
        },
        well: "#181C18",
      },
      borderRadius: {
        card: "18px",
        panel: "14px",
        ctl: "11px",
      },
      boxShadow: {
        soft: "0 4px 20px rgba(48, 53, 47, 0.045), 0 1px 3px rgba(48, 53, 47, 0.03)",
        hover: "0 8px 28px rgba(48, 53, 47, 0.075), 0 2px 6px rgba(48, 53, 47, 0.04)",
      },
    },
  },
  plugins: [],
};

export default config;
