import React from "react";
import ReactDOM from "react-dom/client";
import { PrivyProvider } from "@privy-io/react-auth";
import App from "./App";
import "./theme.css";

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <PrivyProvider appId="cmxh543z200jk0hjyp48p5r98" config={{ embeddedWallets: { ethereum: { createOnLogin: "users-without-wallets" } } }}><App /></PrivyProvider>
  </React.StrictMode>,
);
