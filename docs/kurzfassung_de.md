# Kurzfassung

**Hinderniserkennung mit Kamera und LiDAR in ROS 2**, mit Selbstdiagnose der Sensoren.

Das System erkennt Hindernisse in LiDAR-Scans (Bodensegmentierung, Clustering, orientierte 3D-Boxen) und
klassifiziert sie mit einer semantischen Kamerasegmentierung auf der GPU (SegFormer-B2, TensorRT, FP16) als
Fahrzeug, Fußgänger oder Zweirad. Die Ausgabe ist `autoware_perception_msgs/DetectedObjects`.

Ein Health-Monitor erkennt ausgefallene, verschwommene, eingefrorene oder schwarze Kamerabilder sowie
ausgefallene oder teilweise verdeckte LiDAR-Scans. Bei einem Kamerafehler schaltet er die Segmentierung über den
Lifecycle ab; die Objekte erhalten dann Klassen allein aus der Boxgröße (als solche markiert). Die Schwellen
stammen aus Trainingsdaten; der Umschaltpunkt liegt dort, wo die Kamera schlechtere Klassen liefert als der
LiDAR-Rückfall.

Prüfung: Unit- und Node-Tests (GTest), Software-in-the-Loop-Test mit Fehlerinjektion (launch_testing),
Anforderungen mit IDs und automatisch erzeugtem Testbericht, CI mit Sanitizern und 99 % Zeilenabdeckung der
Kernbibliothek. Auf einem 45-Sekunden-Abschnitt der zurückgehaltenen KITTI-Sequenz 08 mit sechs injizierten
Fehlern besteht der SIL-Test alle neun Anforderungen; die Latenz vom Scan bis zur klassifizierten Objektliste
liegt bei p99 78,8 ms (RTX 4090). Die Genauigkeitswerte stammen aus allen 4071 Scans der Sequenz 08.

Ergebnisse, Grenzen und Vergleich mit Patchwork++ und Autoware: siehe [results.md](results.md).
