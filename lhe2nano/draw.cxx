//
// e+e- -> W+W- (undecayed), sqrt(s) = 164 GeV, lhe2nano output
//
// Run:
//     root -l ee_ww_164.root draw.cxx
//
// left : cos(theta) of the W- with respect to the incoming e- direction
// right: helicity of W+ and W- (LHE spin column)
// histograms normalised to the cross section: weight = genWeight / N  ->  pb
//

void draw() {

  TTree* tree = (TTree*) _file0->Get("Events");
  int nEvents = tree->GetEntries();

  TH1F* h_costheta = new TH1F ("h_costheta", "", 40, -1, 1);
  TH1F* h_hel_wm   = new TH1F ("h_hel_wm",   "", 3, -1.5, 1.5);
  TH1F* h_hel_wp   = new TH1F ("h_hel_wp",   "", 3, -1.5, 1.5);

  TTreeReader reader(tree);
  TTreeReaderValue<UInt_t> nGenPart (reader, "nGenPart");
  TTreeReaderArray<int>    pdgId    (reader, "GenPart_pdgId");
  TTreeReaderArray<int>    status   (reader, "GenPart_status");
  TTreeReaderArray<float>  eta      (reader, "GenPart_eta");
  TTreeReaderArray<float>  spin     (reader, "GenPart_spin");
  TTreeReaderArray<float>  inpz     (reader, "GenPart_incomingpz");
  TTreeReaderValue<float>  genWeight(reader, "genWeight");

  while (reader.Next()) {
    float weight = *genWeight / nEvents;

    //---- direction of the incoming e-
    float sign_eminus = 0;
    for (unsigned int iPart = 0; iPart < *nGenPart; iPart++) {
      if (status[iPart] == -1 && pdgId[iPart] == 11) sign_eminus = (inpz[iPart] > 0) ? 1 : -1;
    }

    for (unsigned int iPart = 0; iPart < *nGenPart; iPart++) {
      if (status[iPart] != 1) continue;
      if (pdgId[iPart] == -24) {
        h_costheta->Fill (sign_eminus * TMath::TanH(eta[iPart]), weight);
        h_hel_wm->Fill (spin[iPart], weight);
      }
      if (pdgId[iPart] == 24) h_hel_wp->Fill (spin[iPart], weight);
    }
  }

  gStyle->SetOptStat(0);

  TCanvas* cc = new TCanvas ("cc", "", 1200, 550);
  cc->Divide(2, 1);

  //---- cos(theta)
  cc->cd(1);
  gPad->SetLeftMargin(0.15);
  gPad->SetGrid();
  h_costheta->Scale(1., "width");
  h_costheta->SetLineColor(kBlue);
  h_costheta->SetLineWidth(2);
  h_costheta->SetFillColor(kBlue);
  h_costheta->SetFillStyle(3004);
  h_costheta->GetXaxis()->SetTitle("cos#theta(W^{-}, e^{-})");
  h_costheta->GetYaxis()->SetTitle("d#sigma/dcos#theta [pb]");
  h_costheta->GetYaxis()->SetTitleOffset(1.5);
  h_costheta->SetMinimum(0);
  h_costheta->Draw("hist");

  TPaveText* pave = new TPaveText (0.18, 0.75, 0.55, 0.88, "NDC");
  pave->SetBorderSize(1);
  pave->SetFillColor(kWhite);
  pave->AddText("e^{+}e^{-} #rightarrow W^{+}W^{-}, #sqrt{s} = 164 GeV");
  pave->AddText(Form("#sigma = %.2f pb (MG5 LO)", h_costheta->Integral("width")));
  pave->Draw();

  //---- helicity
  cc->cd(2);
  gPad->SetLeftMargin(0.15);
  gPad->SetGrid();
  // fractions
  h_hel_wm->Scale(1. / h_hel_wm->Integral());
  h_hel_wp->Scale(1. / h_hel_wp->Integral());
  h_hel_wm->SetLineColor(kRed);
  h_hel_wm->SetLineWidth(2);
  h_hel_wp->SetLineColor(kBlue);
  h_hel_wp->SetLineWidth(2);
  h_hel_wp->SetLineStyle(2);
  h_hel_wm->GetXaxis()->SetTitle("W helicity");
  h_hel_wm->GetYaxis()->SetTitle("fraction");
  h_hel_wm->GetYaxis()->SetTitleOffset(1.5);
  h_hel_wm->GetXaxis()->SetBinLabel(1, "-1");
  h_hel_wm->GetXaxis()->SetBinLabel(2, "0 (L)");
  h_hel_wm->GetXaxis()->SetBinLabel(3, "+1");
  h_hel_wm->GetXaxis()->SetLabelSize(0.06);
  h_hel_wm->SetMinimum(0);
  h_hel_wm->SetMaximum(1);
  h_hel_wm->Draw("hist");
  h_hel_wp->Draw("hist same");

  TLegend* leg = new TLegend (0.55, 0.75, 0.88, 0.88);
  leg->SetBorderSize(1);
  leg->AddEntry(h_hel_wm, "W^{-}", "l");
  leg->AddEntry(h_hel_wp, "W^{+}", "l");
  leg->Draw();

  for (int iBin = 1; iBin <= 3; iBin++) {
    std::cout << " helicity " << h_hel_wm->GetBinCenter(iBin) << " : W- " << h_hel_wm->GetBinContent(iBin) << "  W+ " << h_hel_wp->GetBinContent(iBin) << std::endl;
  }

  cc->SaveAs("ee_ww_164.png");
}
