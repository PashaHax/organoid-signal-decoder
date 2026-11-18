# Data request template

For contacting labs about MEA recordings (team task 24). Adapt the first paragraph to the lab's own paper, fill in the placeholders, and give it to Guri to send, so no lab gets several emails from us.

What makes a dataset useful is what a second cross-lab test needs: **the same cultures recorded at several known ages**, during maturation. Recordings of one time point per culture, or of cultures declining at the end of their life, can't test the model.

---

```text
Subject: Data request: longitudinal MEA recordings of brain organoids (NYIT student research)

Dear Dr. [Last name],

We are a student research team at the New York Institute of Technology (NYIT) building a model that estimates the developmental stage of brain organoids and neuronal cultures from multi-electrode array (MEA) recordings. [One sentence on their paper, e.g. "We read your 2024 paper on ... with great interest."] We test whether our model works on recordings from labs other than the ones it was trained on, and we would be very grateful for data from your lab. Below is what would be most useful, so you can tell quickly whether you have a suitable dataset.

Most useful
1. The same organoids or wells recorded at several ages: ideally 3 or more time points per culture, during maturation (for example, the first weeks to a few months after formation) rather than at the end of the culture's life.
2. The age of every recording in days, and what it counts from (organoid formation, start of differentiation, or plating onto the MEA).
3. Enough independent cultures: ideally around 20 or more organoids or wells, preferably from more than one batch, with IDs that link each one's recordings across days.
4. Spontaneous activity: a few minutes per recording without stimulation, or with every stimulation period clearly marked.
5. Spike times (timestamp and electrode for each spike, with the detection method and threshold) or continuous raw voltage at 10 kHz or more.

Also helpful
6. Per recording: culture or well ID, batch, cell line or donor, recording date and duration, sampling rate, MEA type and electrode layout.
7. Anything else that happened to the cultures, with dates: medium changes, drugs or treatments, and wells that were excluded and why.
8. Any common format: NWB is ideal; HDF5, CSV or vendor files (Axion, MaxWell, Multi Channel Systems) also work.

Terms
Please let us know whether we may use the data for research and publish results from it (in our report and possibly a paper), how you would like to be cited, whether all five members of our team may access it, and any conditions. We would store the data securely, never redistribute it, and follow any terms you set.

If you have something close but not exactly this, a short description (number of cultures, ages, recording schedule, format and total size) would let us check before you send anything.

Thank you very much for your time.

Kind regards,
[Name]
[Program], New York Institute of Technology
[Faculty advisor, if any]
[Email]
```
