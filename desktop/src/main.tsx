import { createRoot } from "react-dom/client";
import { App } from "./App";
import { Desktop } from "./controller";
import "./style.css";

createRoot(document.getElementById("root")!).render(<App desk={new Desktop()} />);
