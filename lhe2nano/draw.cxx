//
// e+e- -> W+W- (undecayed), lhe2nano output
//
// Run:
//     root -l ee_ww_164.root draw.cxx
//
// left : mWW, invariant mass of the W+W- system
// right: pT of W+ and W-
// histograms normalised to the cross section: weight = genWeight / N  ->  pb
//

void draw() {

  TTree* tree = (TTree*) _file0->Get("Events");
  int nEvents = tree->GetEntries();

  TH1F* h_mww   = new TH1F ("h_mww",   "", 80, 140, 180);
  TH1F* h_pt_wp = new TH1F ("h_pt_wp", "", 40, 0, 20);
  TH1F* h_pt_wm = new TH1F ("h_pt_wm", "", 40, 0, 20);

  TTreeReader reader(tree);
  TTreeReaderValue<UInt_t> nGenPart (reader, "nGenPart");
  TTreeReaderArray<int>    pdgId    (reader, "GenPart_pdgId");
  TTreeReaderArray<int>    status   (reader, "GenPart_status");
  TTreeReaderArray<float>  pt       (reader, "GenPart_pt");
  TTreeReaderArray<float>  eta      (reader, "GenPart_eta");
  TTreeReaderArray<float>  phi      (reader, "GenPart_phi");
  TTreeReaderArray<float>  mass     (reader, "GenPart_mass");
  TTreeReaderValue<float>  genWeight(reader, "genWeight");

  while (reader.Next()) {
    float weight = *genWeight / nEvents;

    TLorentzVector wp, wm;
    bool found_wp = false;
    bool found_wm = false;
    for (unsigned int iPart = 0; iPart < *nGenPart; iPart++) {
      if (status[iPart] != 1) continue;
      if (pdgId[iPart] ==  24) { wp.SetPtEtaPhiM(pt[iPart], eta[iPart], phi[iPart], mass[iPart]); found_wp = true; }
      if (pdgId[iPart] == -24) { wm.SetPtEtaPhiM(pt[iPart], eta[iPart], phi[iPart], mass[iPart]); found_wm = true; }
    }
    if (!found_wp || !found_wm) continue;

    h_mww->Fill ((wp + wm).M(), weight);
    h_pt_wp->Fill (wp.Pt(), weight);
    h_pt_wm->Fill (wm.Pt(), weight);
  }

  gStyle->SetOptStat(0);

  TCanvas* cc = new TCanvas ("cc", "", 1200, 550);
  cc->Divide(2, 1);

  //---- mWW
  cc->cd(1);
  gPad->SetLeftMargin(0.15);
  gPad->SetGrid();
  h_mww->Scale(1., "width");
  h_mww->SetLineColor(kBlue);
  h_mww->SetLineWidth(2);
  h_mww->SetFillColor(kBlue);
  h_mww->SetFillStyle(3004);
  h_mww->GetXaxis()->SetTitle("m_{WW} [GeV]");
  h_mww->GetYaxis()->SetTitle("d#sigma/dm_{WW} [pb/GeV]");
  h_mww->GetYaxis()->SetTitleOffset(1.5);
  h_mww->SetMinimum(0);
  h_mww->Draw("hist");

  TPaveText* pave = new TPaveText (0.18, 0.75, 0.52, 0.88, "NDC");
  pave->SetBorderSize(1);
  pave->SetFillColor(kWhite);
  pave->AddText("e^{+}e^{-} #rightarrow W^{+}W^{-}");
  pave->AddText(Form("#sigma = %.2f pb (MG5 LO)", h_mww->Integral("width")));
  pave->Draw();

  //---- pT
  cc->cd(2);
  gPad->SetLeftMargin(0.15);
  gPad->SetGrid();
  h_pt_wm->Scale(1., "width");
  h_pt_wp->Scale(1., "width");
  h_pt_wm->SetLineColor(kRed);
  h_pt_wm->SetLineWidth(2);
  h_pt_wp->SetLineColor(kBlue);
  h_pt_wp->SetLineWidth(2);
  h_pt_wp->SetLineStyle(2);
  h_pt_wm->GetXaxis()->SetTitle("p_{T}^{W} [GeV]");
  h_pt_wm->GetYaxis()->SetTitle("d#sigma/dp_{T} [pb/GeV]");
  h_pt_wm->GetYaxis()->SetTitleOffset(1.5);
  h_pt_wm->SetMinimum(0);
  h_pt_wm->SetMaximum(1.2 * std::max(h_pt_wm->GetMaximum(), h_pt_wp->GetMaximum()));
  h_pt_wm->Draw("hist");
  h_pt_wp->Draw("hist same");

  TLegend* leg = new TLegend (0.20, 0.75, 0.45, 0.88);
  leg->SetBorderSize(1);
  leg->AddEntry(h_pt_wm, "W^{-}", "l");
  leg->AddEntry(h_pt_wp, "W^{+}", "l");
  leg->Draw();

  cc->SaveAs("ee_ww_164.png");
}
